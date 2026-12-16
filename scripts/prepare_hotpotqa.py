import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unimem.data import read_jsonl
from unimem.prepare import write_splits
from unimem.retrieval import CorpusBM25


def sample(dataset, size, rng):
    picked = dataset.select(rng.sample(range(len(dataset)), size))
    return [{"question": ex["question"], "answer": ex["answer"], "group": ex["type"]} for ex in picked]


def load_questions(train, dev, test, seed):
    from datasets import load_dataset

    pool = sample(load_dataset("hotpot_qa", "distractor", split="train"), train + dev + test, random.Random(seed))
    return {"train": pool[:train], "dev": pool[train: train + dev], "test": pool[train + dev:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", default="data/hotpotqa")
    parser.add_argument("--model", default="models/backbone")
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--max_length", type=int, default=6300)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=500)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    splits = load_questions(args.train, args.dev, args.test, args.seed)
    index = CorpusBM25(read_jsonl(args.corpus), Path(args.out) / "bm25_index")
    retrieved = {}
    for rows in splits.values():
        for row, hits in zip(rows, index.search([r["question"] for r in rows], args.top_k)):
            retrieved[row["question"]] = [{"title": d["title"], "text": d["text"]} for d in hits]
    write_splits(splits, lambda s: retrieved[s["question"]], "hotpotqa", args.model, args.max_length, args.out)


if __name__ == "__main__":
    main()
