"""Create validation sets from training data. Upstream dev duplicates test."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import PATHS


def split_train(rows, labels, test, seed):
    """Reserve up to 500 examples/class while keeping a training pool."""
    rng = random.Random(seed)
    excluded = {row["sentence"] for row in test}
    groups = defaultdict(list)
    for row in rows:
        if row["label"] in labels and row["sentence"] not in excluded:
            groups[row["label"]].append(row)
            excluded.add(row["sentence"])
    size = sum(map(len, groups.values()))
    # For small tasks retain at least 90% of examples if 1,000 won't fit.
    fraction = max(0.10, 1 - 1000 / max(1, size))
    train, dev = [], []
    for label in labels:
        group = groups[label]
        rng.shuffle(group)
        n = min(500, max(0, len(group) - 1), round(len(group) * fraction))
        dev.extend(group[:n])
        train.extend(group[n:])
    if not train or not dev:
        raise ValueError("Insufficient unique examples to form disjoint splits")
    return train, dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, folder in PATHS.items():
        src = args.source / folder
        dst = args.destination / folder
        dst.mkdir(parents=True)
        labels, rows, test = [
            json.loads((src / f"{s}.json").read_text()) for s in ("labels", "train", "test")
        ]
        train, dev = split_train(rows, labels, test, f"{args.seed}/{name}")
        for key, data in {"labels": labels, "train": train, "dev": dev, "test": test}.items():
            (dst / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False))
        print(name, "train", len(train), "dev", len(dev), "test", len(test))


if __name__ == "__main__":
    main()
