import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unimem import distributed as D
from unimem.config import load_config
from unimem.data import Collator, load_split, write_jsonl
from unimem.evaluation import evaluate
from unimem.model import build_model
from unimem.tasks import TASKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--ckpt", default="model.pt")
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    run = Path(args.run_dir)
    cfg = load_config(run / "config.yaml", args.set)
    device = D.setup()
    task = TASKS[cfg.data.task]
    model, tokenizer = build_model(cfg.model, device, run / args.ckpt)
    collator = Collator(task, tokenizer, cfg.data.max_docs, cfg.model.latent_len)
    results = {}
    for split in args.splits:
        metrics, records = evaluate(model, tokenizer, task, collator, load_split(cfg.data, split), cfg.eval)
        results[split] = metrics
        if D.is_main():
            write_jsonl(run / f"predictions_{split}_{Path(args.ckpt).stem}.jsonl", records)
            print(split, json.dumps(metrics), flush=True)
    if D.is_main():
        with open(run / f"eval_{Path(args.ckpt).stem}.json", "w") as f:
            json.dump(results, f, indent=2)
    D.cleanup()


if __name__ == "__main__":
    main()
