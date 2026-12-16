import json
from pathlib import Path

import torch


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(cfg, split):
    rows = read_jsonl(Path(cfg.root) / f"{split}.jsonl")
    return [dict(row, id=index) for index, row in enumerate(rows)]


def pad(sequences, value, side):
    length = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), length), value, dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.long)
    for i, s in enumerate(sequences):
        span = slice(length - len(s), length) if side == "left" else slice(0, len(s))
        ids[i, span] = torch.tensor(s, dtype=torch.long)
        mask[i, span] = 1
    return ids, mask


def chat_prompt(tokenizer, task, question, contexts):
    return tokenizer.apply_chat_template(task.messages(question, contexts), tokenize=False, add_generation_prompt=True)


class Collator:
    def __init__(self, task, tokenizer, max_docs, latent_len):
        self.task = task
        self.tokenizer = tokenizer
        self.max_docs = max_docs
        self.latent_len = latent_len

    def encode(self, texts):
        return [self.tokenizer(t, add_special_tokens=False).input_ids for t in texts]

    def __call__(self, rows):
        contexts = [row["contexts"][: self.max_docs] for row in rows]
        prompts = [chat_prompt(self.tokenizer, self.task, r["question"], c) for r, c in zip(rows, contexts)]
        memories = [self.task.compressor_input(r["question"], c, self.latent_len) for r, c in zip(rows, contexts)]
        targets = [r.get("target", r["answer"]) + self.tokenizer.eos_token for r in rows]
        pad_id = self.tokenizer.pad_token_id
        memory_ids, memory_mask = pad(self.encode(memories), pad_id, "left")
        prompt_ids, prompt_mask = pad(self.encode(prompts), pad_id, "left")
        target_ids, target_mask = pad(self.encode(targets), pad_id, "right")
        return {
            "memory_ids": memory_ids, "memory_mask": memory_mask,
            "prompt_ids": prompt_ids, "prompt_mask": prompt_mask,
            "target_ids": target_ids, "target_mask": target_mask,
            "rows": rows,
        }


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
