"""Summarize completed runs without pooling different experimental settings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def summarize(paths):
    groups = defaultdict(dict)
    for path in paths:
        report = json.loads(path.read_text())
        config = report["config"].copy()
        seed = config.pop("seed")
        order = config.pop("order")
        if len(report["stages"]) != len(report["tasks"]):
            raise ValueError(f"Expected a complete training run in {path}")
        key = (json.dumps(config, sort_keys=True), order)
        if seed in groups[key]:
            raise ValueError(f"Duplicate run for order {order} seed {seed}")
        groups[key][seed] = report["stages"][-1]

    results = []
    for (config, order), runs in sorted(groups.items()):
        row = {"config": json.loads(config), "order": order, "seeds": sorted(runs)}
        for name in ("aa", "af", "idle_fraction", "effective_rank"):
            values = [s[name] for s in runs.values() if s.get(name) is not None]
            row[name] = {
                "n": len(values),
                "mean": mean(values) if values else None,
                "std": stdev(values) if len(values) > 1 else None,
            }
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    print(json.dumps(summarize(parser.parse_args().reports), indent=2))
