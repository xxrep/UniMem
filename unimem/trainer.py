import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

from unimem import distributed as D
from unimem.config import save_config
from unimem.data import Collator, load_split, to_device, write_jsonl
from unimem.evaluation import evaluate
from unimem.model import build_model
from unimem.tasks import TASKS


class Run:
    def __init__(self, cfg, name):
        self.cfg = cfg
        self.dir = Path(cfg.output_dir) / cfg.data.task / name
        self.device = D.setup()
        D.seed_everything(cfg.seed)
        self.task = TASKS[cfg.data.task]
        self.model, self.tokenizer = build_model(cfg.model, self.device)
        D.seed_everything(cfg.seed + D.rank())
        self.collator = Collator(self.task, self.tokenizer, cfg.data.max_docs, cfg.model.latent_len)
        self.dev, self.test = load_split(cfg.data, "dev"), load_split(cfg.data, "test")
        rows = load_split(cfg.data, "train")
        random.Random(cfg.seed).shuffle(rows)
        cut = int(len(rows) * cfg.sft.share)
        self.sft_rows, self.grpo_rows = rows[:cut], rows[cut:]
        self.best = None
        if D.is_main():
            self.dir.mkdir(parents=True, exist_ok=True)
            save_config(cfg, self.dir / "config.yaml")

    def log(self, **entry):
        if D.is_main():
            entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            print(json.dumps(entry), flush=True)
            with open(self.dir / "history.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")

    def validate(self, step):
        metrics, _ = evaluate(self.model, self.tokenizer, self.task, self.collator, self.dev, self.cfg.eval)
        self.log(event="dev", step=step, **{k: v for k, v in metrics.items() if k != "groups"})
        if self.best is None or metrics[self.task.metric] > self.best:
            self.best = metrics[self.task.metric]
            if D.is_main():
                torch.save(self.model.trainable_state_dict(), self.dir / "model.pt")
            D.barrier()

    def finish(self):
        self.model.load_trainable(torch.load(self.dir / "model.pt", map_location=self.device))
        metrics, records = evaluate(self.model, self.tokenizer, self.task, self.collator, self.test, self.cfg.eval)
        self.log(event="test", **{k: v for k, v in metrics.items() if k != "groups"})
        if D.is_main():
            write_jsonl(self.dir / "predictions_test.jsonl", records)
            with open(self.dir / "metrics.json", "w") as f:
                json.dump({"dev": self.best, "test": metrics}, f, indent=2)
        return metrics

    def reward(self, text, answer):
        scores = self.task.score(text, answer)
        return sum(scores[k] for k in self.cfg.grpo.reward) / len(self.cfg.grpo.reward)

    def sampler(self, rows):
        return DistributedSampler(rows, D.world_size(), D.rank(), shuffle=True, seed=self.cfg.seed)

    def sample(self, prompt_ids, prompt_mask, soft=None):
        c = self.cfg.grpo
        kwargs = dict(do_sample=True, temperature=c.temperature, top_p=c.top_p, top_k=0,
                      max_new_tokens=self.cfg.eval.max_new_tokens)
        if soft is None:
            tokens = self.model.lm.generate(input_ids=prompt_ids, attention_mask=prompt_mask, **kwargs)
            return tokens[:, prompt_ids.size(1):]
        return self.model.generate(prompt_ids, prompt_mask, soft, **kwargs)


class Optimizer:
    def __init__(self, model, c):
        self.c = c
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.inner = torch.optim.AdamW(model.parameter_groups(c.lr, c.lr_proj), weight_decay=c.weight_decay)
        self.rates = [group["lr"] for group in self.inner.param_groups]

    def step(self, progress):
        scale = cosine(progress, self.c.warmup_ratio)
        for group, rate in zip(self.inner.param_groups, self.rates):
            group["lr"] = rate * scale
        D.all_reduce_grads(self.params)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.c.max_grad_norm)
        self.inner.step()
        self.inner.zero_grad(set_to_none=True)
        return {"grad_norm": norm.item(), "lr": self.rates[0] * scale}


def cosine(progress, warmup):
    if progress < warmup:
        return progress / warmup
    return 0.5 * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup)))


def masked_mean(values, mask):
    return (values * mask).sum(-1) / mask.sum(-1).clamp(min=1)


@torch.no_grad()
def demonstrations(run):
    model, c = run.model, run.cfg.sft
    model.eval()
    model.clear()
    kept = []
    for row in run.sft_rows[D.rank():: D.world_size()]:
        batch = to_device(run.collator([row]), run.device)
        tokens = run.sample(batch["prompt_ids"].expand(c.samples, -1), batch["prompt_mask"].expand(c.samples, -1))
        texts = {t.strip() for t in run.tokenizer.batch_decode(tokens, skip_special_tokens=True)}
        correct = sorted((t for t in texts if run.reward(t, row["answer"]) >= c.min_reward), key=lambda t: (len(t), t))
        kept += [dict(row, target=t) for t in correct[: c.keep]]
    kept = sorted(D.gather(kept), key=lambda r: (r["id"], r["target"]))
    run.log(event="demonstrations", kept=len(kept), questions=len({r["id"] for r in kept}), total=len(run.sft_rows))
    return kept


def sft(run):
    model, c = run.model, run.cfg.sft
    rows = demonstrations(run)
    sampler = run.sampler(rows)
    loader = DataLoader(rows, batch_size=c.batch_size, sampler=sampler, collate_fn=run.collator)
    optimizer = Optimizer(model, c)
    total, step = c.epochs * math.ceil(len(loader) / c.grad_accum), 0
    model.train()
    for epoch in range(c.epochs):
        sampler.set_epoch(epoch)
        for i, batch in enumerate(loader):
            batch = to_device(batch, run.device)
            logprobs = model(
                batch["memory_ids"], batch["memory_mask"], batch["prompt_ids"], batch["prompt_mask"],
                batch["target_ids"],
            )
            loss = -masked_mean(logprobs, batch["target_mask"]).mean()
            (loss / c.grad_accum).backward()
            if (i + 1) % c.grad_accum and i + 1 != len(loader):
                continue
            step += 1
            run.log(event="sft", step=step, loss=loss.item(), **optimizer.step(step / total))


def completion_mask(tokens, stop_ids):
    stop = torch.isin(tokens, torch.tensor(stop_ids, device=tokens.device))
    before = stop.long().cumsum(-1) - stop.long()
    return (before == 0).long()


@torch.no_grad()
def rollout(run, row):
    model, c = run.model, run.cfg.grpo
    batch = to_device(run.collator([row]), run.device)
    soft = model.condition(batch["memory_ids"], batch["memory_mask"])
    prompt_ids, prompt_mask = (batch[k].expand(c.group_size, -1) for k in ("prompt_ids", "prompt_mask"))
    tokens = run.sample(prompt_ids, prompt_mask, soft)
    model.clear()
    mask = completion_mask(tokens, model.lm.generation_config.eos_token_id)
    length = int(mask.sum(-1).max())
    texts = run.tokenizer.batch_decode(tokens, skip_special_tokens=True)
    rewards = torch.tensor([run.reward(t, row["answer"]) for t in texts], device=run.device)
    advantages = rewards - rewards.mean()
    if c.normalize_advantages:
        advantages = advantages / (rewards.std() + 1e-4)
    return {"id": row["id"], "batch": batch, "tokens": tokens[:, :length], "mask": mask[:, :length],
            "rewards": rewards, "advantages": advantages}


def policy_loss(run, reference, group, scale):
    model, c = run.model, run.cfg.grpo
    batch, tokens, mask = group["batch"], group["tokens"], group["mask"]
    size = tokens.size(0)
    args = (
        batch["memory_ids"], batch["memory_mask"], batch["prompt_ids"].expand(size, -1),
        batch["prompt_mask"].expand(size, -1), tokens,
    )
    if "ref" not in group:
        with torch.no_grad():
            group["ref"] = torch.func.functional_call(model, reference, args)
    logprobs = model(*args)
    old = group.setdefault("old", logprobs.detach())
    ratio = torch.exp(logprobs - old)
    advantage = group["advantages"][:, None]
    surrogate = torch.min(ratio * advantage, ratio.clamp(1 - c.clip_ratio, 1 + c.clip_ratio) * advantage)
    log_ratio = group["ref"] - logprobs
    kl = torch.exp(log_ratio) - log_ratio - 1
    (-((surrogate - c.kl_coef * kl) * mask).sum() * scale).backward()
    return (kl * mask).sum().item()


def grpo(run):
    model, c = run.model, run.cfg.grpo
    reference = model.trainable_state_dict()
    optimizer = Optimizer(model, c)
    pool, step = run.grpo_rows, 0
    model.eval()
    for epoch in range(c.epochs):
        sampler = run.sampler(pool)
        sampler.set_epoch(epoch)
        rows = [pool[i] for i in sampler]
        starts = range(0, len(rows), c.queries_per_step)
        solved = []
        for index, start in enumerate(starts, 1):
            groups = [rollout(run, row) for row in rows[start: start + c.queries_per_step]]
            solved += [g["id"] for g in groups if g["rewards"].min() >= 1]
            active = [g for g in groups if g["rewards"].max() - g["rewards"].min() > c.min_spread]
            total = D.all_reduce(sum(g["mask"].sum().item() for g in active))
            stats = {}
            for _ in range(c.updates_per_batch if total else 0):
                kl = sum(policy_loss(run, reference, g, D.world_size() / total) for g in active)
                stats = {"kl": D.all_reduce(kl) / total, **optimizer.step((epoch + index / len(starts)) / c.epochs)}
            step += 1
            queries = D.all_reduce(len(groups))
            run.log(
                event="grpo", step=step, epoch=epoch, pool=len(pool),
                reward=D.all_reduce(sum(g["rewards"].mean().item() for g in groups)) / queries,
                active=D.all_reduce(len(active)) / queries, **stats,
            )
            if c.eval_every and step % c.eval_every == 0:
                run.validate(step)
        solved = set(D.gather(solved))
        pool = [row for row in pool if row["id"] not in solved]
        if not c.eval_every:
            run.validate(step)
    if c.eval_every and step % c.eval_every:
        run.validate(step)


def train(cfg, name):
    run = Run(cfg, name)
    sft(run)
    grpo(run)
    metrics = run.finish()
    D.cleanup()
    return metrics
