import argparse
import ast
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unimem.prepare import add_common_args, holdout_split, write_splits
from unimem.retrieval import ScopedBM25

QUESTION_TYPES = {
    "recall_user_shared_facts": "recall_facts",
    "recalling_facts_mentioned_by_the_user": "recall_facts",
    "suggest_new_ideas": "suggest_new_ideas",
    "acknowledge_latest_user_preferences": "acknowledge_latest_preferences",
    "track_full_preference_evolution": "track_preference_evolution",
    "recalling_the_reasons_behind_previous_updates": "revisit_update_reasons",
    "revisit_reasons_behind_preference_updates": "revisit_update_reasons",
    "provide_preference_aligned_recommendations": "aligned_recommendations",
    "generalizing_to_new_scenarios": "generalize_to_new_scenarios",
    "generalize_to_new_scenarios": "generalize_to_new_scenarios",
}


def load_contexts(paths):
    contexts = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                for cid, messages in json.loads(line).items():
                    if len(messages) > len(contexts.get(cid, [])):
                        contexts[cid] = messages
    return {
        cid: [{"turn": i, "role": m["role"], "text": m["content"]} for i, m in enumerate(messages) if m["content"]]
        for cid, messages in contexts.items()
    }


def load_questions(paths):
    samples = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                options = ast.literal_eval(row["all_options"])
                samples.append({
                    "question": row["user_question_or_message"] + "\n\n" + "\n".join(options),
                    "answer": row["correct_answer"],
                    "group": QUESTION_TYPES[row["question_type"]],
                    "persona": row["persona_id"],
                    "_topic": row["topic"],
                    "_context": row["shared_context_id"],
                    "_end": int(row["end_index_in_shared_context"]),
                })
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", nargs="+", required=True)
    parser.add_argument("--contexts", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    add_common_args(parser, "data/personamem")
    args = parser.parse_args()
    index = ScopedBM25(load_contexts(args.contexts))
    samples = load_questions(args.questions)
    topic = lambda s: (s["persona"], s["_topic"])
    order = lambda s: random.Random(f"{args.seed}:{s['persona']}:{s['_topic']}").random()
    splits = holdout_split(samples, lambda s: s["persona"], topic, order, args.dev_ratio, args.test_ratio)

    def retrieve(s):
        return index.search(s["_context"], s["question"], args.top_k, accept=lambda d: d["turn"] <= s["_end"])

    write_splits(splits, retrieve, "personamem", args.model, args.max_length, args.out)


if __name__ == "__main__":
    main()
