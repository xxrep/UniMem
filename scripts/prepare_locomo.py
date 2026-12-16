import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unimem.prepare import add_common_args, holdout_split, write_splits
from unimem.retrieval import ScopedBM25

CATEGORIES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
EVIDENCE = re.compile(r"D(\d+):(\d+)")


def load_turns(conversation):
    turns = []
    sessions = sorted((k for k in conversation if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
    for session in sessions:
        date = conversation[f"{session}_date_time"].split(" on ", 1)[-1]
        for turn in conversation[session]:
            if turn.get("text"):
                text = f'{turn["speaker"]} said, "{turn["text"]}"'
                turns.append({"date": date, "turn": turn["dia_id"], "text": text})
    return turns


def evidence_turns(qa):
    return [(int(s), int(t)) for s, t in EVIDENCE.findall(" ".join(qa.get("evidence", [])))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    add_common_args(parser, "data/locomo", top_k=100, max_length=10000)
    args = parser.parse_args()
    with open(args.input) as f:
        data = json.load(f)
    turns = {conv["sample_id"]: load_turns(conv["conversation"]) for conv in data}
    index = ScopedBM25(turns, key=lambda turn: f"{turn['date']} {turn['text']}")
    samples = [
        {"question": qa["question"], "answer": str(qa["answer"]), "group": CATEGORIES[qa["category"]],
         "conversation": conv["sample_id"], "_time": max(evidence_turns(qa), default=(0, 0))}
        for conv in data for qa in conv["qa"] if qa["category"] in CATEGORIES
    ]
    splits = holdout_split(
        samples, lambda s: s["conversation"], lambda s: (s["conversation"], s["question"]), lambda s: s["_time"],
        args.dev_ratio, args.test_ratio,
    )
    write_splits(splits, lambda s: index.search(s["conversation"], s["question"], args.top_k), "locomo",
                 args.model, args.max_length, args.out)


if __name__ == "__main__":
    main()
