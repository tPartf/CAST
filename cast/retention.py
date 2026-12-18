"""Single-task LoRA-B retention experiment for Figure 1."""

import json

import torch

from .data import load_task
from .run import parser, setup


@torch.no_grad()
def select(cast, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("Each retained fraction must be in (0, 1]")
    scores = torch.cat([b.abs().flatten() for b in cast.matrices])
    k = max(1, round(fraction * scores.numel()))
    mask = torch.zeros_like(scores, dtype=torch.uint8)
    mask[scores.topk(k, sorted=False).indices] = 1
    for layer, values in zip(
        cast.layers.values(), mask.split([b.numel() for b in cast.matrices])
    ):
        layer.owner.copy_(values.view_as(layer.owner))
    return k


def main():
    p = parser()
    p.description = __doc__
    p.add_argument("--task", required=True, choices=["dbpedia", "multirc", "imdb", "sst2"])
    p.add_argument(
        "--fractions", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.10, 0.20, 0.50]
    )
    args = p.parse_args()
    if args.evaluate:
        p.error("Retention trains a fresh adapter")
    args.output.mkdir(exist_ok=False, parents=True)
    trainer = setup(args)
    splits, stats = load_task(args.data, args.task, trainer.tokenizer, args)
    info = trainer.train_task(splits["train"], splits["dev"], dense=True)
    curve = []
    for fraction in sorted(set(args.fractions + [1.0]), reverse=True):
        kept = select(trainer.cast, fraction)
        accuracy, _ = trainer.evaluate(splits["test"])
        if fraction == 1.0:
            baseline = accuracy
        curve.append(
            {
                "fraction": fraction,
                "kept": kept,
                "accuracy": accuracy,
                "relative_accuracy": accuracy / baseline if baseline else None,
            }
        )
        print(curve[-1], flush=True)
    config = {k: v for k, v in vars(args).items() if k not in ("output", "data")}
    report = {"config": config, "samples": stats, "training": info, "curve": curve}
    (args.output / "retention.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
