import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unimem.config import load_config
from unimem.trainer import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--name", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    train(load_config(args.config, args.set), args.name)


if __name__ == "__main__":
    main()
