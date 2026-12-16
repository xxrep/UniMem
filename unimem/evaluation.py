from collections import defaultdict

import torch

from unimem import distributed as D
from unimem.data import to_device


def summarize(records, task):
    keys = [k for k in records[0]["scores"]]
    metrics = {k: sum(r["scores"][k] for r in records) / len(records) for k in keys}
    groups = defaultdict(list)
    for r in records:
        if r.get("group") is not None:
            groups[str(r["group"])].append(r["scores"][task.metric])
    metrics["n"] = len(records)
    metrics["groups"] = {g: {"n": len(v), task.metric: sum(v) / len(v)} for g, v in sorted(groups.items())}
    return metrics


@torch.no_grad()
def evaluate(model, tokenizer, task, collator, rows, cfg):
    model.eval()
    records = []
    shard = rows[D.rank():: D.world_size()]
    for start in range(0, len(shard), cfg.batch_size):
        batch = to_device(collator(shard[start: start + cfg.batch_size]), model.lm.device)
        soft = model.condition(batch["memory_ids"], batch["memory_mask"])
        tokens = model.generate(
            batch["prompt_ids"], batch["prompt_mask"], soft, do_sample=False, max_new_tokens=cfg.max_new_tokens,
        )
        model.clear()
        for row, text in zip(batch["rows"], tokenizer.batch_decode(tokens, skip_special_tokens=True)):
            records.append({
                "id": row["id"], "question": row["question"], "answer": row["answer"],
                "prediction": text, "group": row.get("group"), "scores": task.score(text, row["answer"]),
            })
    records = sorted(D.gather(records), key=lambda r: r["id"])
    return summarize(records, task), records
