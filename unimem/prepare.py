from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from unimem.data import write_jsonl
from unimem.retrieval import trim
from unimem.tasks import TASKS


def holdout_split(samples, group, unit, order, dev_ratio, test_ratio):
    units = defaultdict(list)
    for s in samples:
        units[unit(s)].append(s)
    groups = defaultdict(list)
    for name, items in units.items():
        groups[group(items[0])].append((max(order(s) for s in items), name, items))
    splits = {"train": [], "dev": [], "test": []}
    for members in groups.values():
        total, seen = sum(len(items) for *_, items in members), 0
        for *_, items in sorted(members):
            share = (seen + len(items) / 2) / total
            split = "train" if share < 1 - dev_ratio - test_ratio else "dev" if share < 1 - test_ratio else "test"
            splits[split] += items
            seen += len(items)
    return splits


def write_splits(splits, retrieve, task, model, max_length, out):
    tokenizer = AutoTokenizer.from_pretrained(model)
    for name, samples in splits.items():
        rows = []
        for s in samples:
            contexts = trim(tokenizer, TASKS[task], s["question"], retrieve(s), max_length)
            rows.append({k: v for k, v in s.items() if not k.startswith("_")} | {"contexts": contexts})
        write_jsonl(Path(out) / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} -> {Path(out) / f'{name}.jsonl'}", flush=True)


def add_common_args(parser, out, top_k=50, max_length=6300):
    parser.add_argument("--out", default=out)
    parser.add_argument("--model", default="models/backbone")
    parser.add_argument("--top_k", type=int, default=top_k)
    parser.add_argument("--max_length", type=int, default=max_length)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
