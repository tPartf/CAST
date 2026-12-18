"""Run a sequence or evaluate a saved adapter on the same test splits."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .adapter import CAST
from .analysis import capacity
from .data import ORDERS, load_task
from .engine import Trainer, metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--order", type=int, choices=ORDERS, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    p.add_argument("--hard-train", action="store_true")
    p.add_argument("--chat", action="store_true", help="Use a non-thinking chat prompt")
    p.add_argument("--argmax", action="store_true", help="Use hard routing at inference")
    p.add_argument("--evaluate", type=Path, help="Load an adapter and its run settings")
    for key, value in {
        "rank": 32,
        "batch": 8,
        "accum": 8,
        "steps": 300,
        "warmup": 30,
        "eval_every": 10,
        "patience": 50,
        "length": 512,
        "max_new_tokens": 16,
        "train_size": 1000,
        "dev_per_class": 500,
        "dev_size": 0,
        "test_size": 0,
        "centroid_size": 32,
        "task_limit": 0,
        "scale": 1.0,
        "lr": 1e-4,
        "vector_lr": 1e-2,
        "probe_lr": 1e-4,
        "probe_fraction": 0.5,
        "temperature": 0.01,
        "route_weight": 1.0,
    }.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return p


def setup(args):
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(
        args.device
    )
    cast = CAST(model, args.rank, args.scale, args.targets, args.temperature)
    return Trainer(cast, tok, args)


def main():
    args = parser().parse_args()
    checkpoint = None
    if args.evaluate:
        checkpoint = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        vars(args).update(checkpoint["config"])
    if not 0 < args.probe_fraction <= 1 or args.warmup < 0:
        raise ValueError("Check probe fraction and warmup")
    if (
        min(
            args.steps,
            args.batch,
            args.accum,
            args.eval_every,
            args.centroid_size,
            args.dev_per_class,
            args.max_new_tokens,
            args.probe_lr,
        )
        <= 0
    ):
        raise ValueError("Counts and probe learning rate must be positive")
    if min(args.train_size, args.dev_size, args.test_size, args.task_limit) < 0:
        raise ValueError("Sample or task limits must be nonnegative")
    if args.device == "cpu" and args.dtype == "float16":
        raise ValueError("Use --dtype float32 on CPU")
    args.output.mkdir(exist_ok=False, parents=True)
    config = {
        k: v for k, v in vars(args).items() if k not in ("output", "data", "device", "evaluate")
    }
    trainer = setup(args)
    cast, tok = trainer.cast, trainer.tokenizer
    tasks = ORDERS[args.order].split()[: args.task_limit or None]
    report = {
        "config": config,
        "tasks": tasks,
        "samples": {},
        "stages": [],
        "environment": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "model_revision": getattr(cast.model.config, "_commit_hash", None),
        },
    }
    tests, history = {}, []
    if checkpoint:
        cast.restore(checkpoint["adapter"])
        tasks = tasks[: len(cast.vectors)]
        report["tasks"] = tasks
        history = checkpoint["history"][:-1]
    for i, name in enumerate(tasks, 1):
        splits, report["samples"][name] = load_task(args.data, name, tok, args)
        tests[name] = splits["test"]
        if checkpoint and i < len(tasks):
            continue
        print(f"Task {i} of {len(tasks)}: {name}", flush=True)
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)
        stage = {} if checkpoint else trainer.train_task(splits["train"], splits["dev"])
        if trainer.device.type == "cuda" and not checkpoint:
            stage["training_peak_bytes"] = torch.cuda.max_memory_allocated(trainer.device)
        stage.update(capacity(cast))
        accuracy, routing = {}, {}
        for task, rows in tests.items():
            accuracy[task], routing[task] = trainer.evaluate(rows)
        history.append(accuracy)
        stage.update(after=name, accuracy=accuracy, routing_counts=routing, **metrics(history))
        report["stages"].append(stage)
        print(json.dumps(stage), flush=True)
        if not checkpoint:
            path = args.output / "adapter.pt"
            torch.save(
                {"adapter": cast.snapshot(), "config": config, "history": history},
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
