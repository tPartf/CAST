"""Task-local optimization and evaluation without task IDs."""

import math
import random

import torch
from torch.nn import functional as F

from .data import batch


def chunks(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def metrics(history):
    """Eqs. 17–18, percentages. Skip undefined zero denominators."""
    final = history[-1]
    rates = []
    for task in final:
        peak = max((row[task] for row in history[:-1] if task in row), default=0)
        if peak:
            rates.append(100 * (peak - final[task]) / peak)
    return {
        "aa": sum(final.values()) / len(final),
        "af": sum(rates) / len(rates) if rates else None,
        "af_tasks": len(rates),
    }


class Trainer:
    def __init__(self, cast, tokenizer, args):
        self.cast, self.tokenizer, self.args = cast, tokenizer, args
        self.device = cast.matrices[0].device
        self.pad = tokenizer.pad_token_id
        if self.pad is None:
            self.pad = tokenizer.eos_token_id

    def inputs(self, rows, supervised=False):
        return batch(rows, self.pad, self.device, supervised)

    def task_loss(self, rows):
        inputs = self.inputs(rows, True)
        labels = inputs.pop("labels")[:, 1:]
        model = self.cast.model
        h = model.base_model(**inputs, use_cache=False).last_hidden_state[:, :-1]
        # Avoid projecting prompt tokens onto a 150k-token vocabulary.
        valid = labels != -100
        logits = model.get_output_embeddings()(h[valid])
        return F.cross_entropy(logits.float(), labels[valid])

    def loss(self, rows, probe=False):
        if probe:
            return self.task_loss(rows)
        logits = self.cast.route(self.cast.features(**self.inputs(rows)))
        task = len(self.cast.vectors)
        target = torch.full((len(rows),), task - 1, device=self.device)
        route_loss = F.cross_entropy(logits, target)
        mode = task if self.args.hard_train else logits.softmax(-1)
        with self.cast.activate(mode):
            return self.task_loss(rows) + self.args.route_weight * route_loss

    def update(self, rows, opt, scaler, probe=False):
        opt.zero_grad(set_to_none=True)
        for part in chunks(rows, self.args.batch):
            loss = self.loss(part, probe)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite objective")
            scaler.scale(loss * (len(part) / len(rows))).backward()
        self.cast.mask_gradients(0 if probe else len(self.cast.vectors))
        scaler.unscale_(opt)
        params = [p for group in opt.param_groups for p in group["params"]]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not scaler.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient")
        scaler.step(opt)
        scaler.update()

    def train_task(self, train, dev, dense=False):
        args, cast = self.args, self.cast
        rng = random.Random(args.seed + len(cast.vectors))
        size = args.batch * args.accum
        sample = rng.sample(train, max(1, int(args.probe_fraction * len(train))))
        scaler = torch.amp.GradScaler(
            "cuda", enabled=args.dtype == "float16", init_scale=4096, growth_interval=1000
        )

        def probe():
            opt = torch.optim.SGD(cast.matrices, lr=args.probe_lr)
            for rows in chunks(sample, size):
                self.update(rows, opt, scaler, probe=True)

        init = rng.sample(train, min(args.centroid_size, len(train)))
        centroid = torch.cat(
            [cast.features(**self.inputs(part)) for part in chunks(init, args.batch)]
        ).mean(0)
        if dense:
            if len(cast.vectors):
                raise ValueError("The dense retention study requires a fresh adapter")
            for layer in cast.layers.values():
                layer.owner.fill_(1)
            cast.vectors.append(torch.nn.Parameter(centroid))
            info = {"task": 1, "idle_fraction": 0.0}
        else:
            info = cast.allocate(centroid, probe)
        print("allocation", info, flush=True)
        opt = torch.optim.AdamW(
            [
                {"params": cast.matrices, "lr": args.lr},
                {"params": [cast.vectors[-1]], "lr": args.vector_lr},
            ],
            eps=1e-4,
            weight_decay=0,
        )
        warm = min(args.warmup, args.steps)
        best, best_step, state = math.inf, 0, None
        queue = []
        for step in range(1, args.steps + 1):
            while len(queue) < size:
                queue.extend(rng.sample(train, len(train)))
            rows, queue = queue[:size], queue[size:]
            factor = (
                step / warm if step <= warm else (args.steps - step + 1) / (args.steps - warm)
            )
            for group, lr in zip(opt.param_groups, (args.lr, args.vector_lr)):
                group["lr"] = lr * factor
            self.update(rows, opt, scaler)
            if step % args.eval_every and step != args.steps:
                continue
            with torch.no_grad():
                score = sum(
                    self.loss(part).item() * len(part) for part in chunks(dev, args.batch)
                ) / len(dev)
            print(f"step {step} dev loss {score:.5f}", flush=True)
            if score < best:
                best, best_step, state = score, step, cast.snapshot()
            elif step - best_step >= args.patience:
                break
        if state is None:
            raise FloatingPointError("No finite validation score")
        cast.restore(state)
        return dict(
            **info,
            steps=step,
            best_step=best_step,
            dev_loss=best,
            probe_size=0 if dense else len(sample),
        )

    @torch.no_grad()
    def predict(self, inputs):
        """Generate labels and expose the per-example mixture for inspection."""
        logits = self.cast.route(self.cast.features(**inputs))
        weights = logits.softmax(-1)
        if getattr(self.args, "argmax", False):
            weights = F.one_hot(logits.argmax(-1), logits.shape[1]).float()
        with self.cast.activate(weights):
            seq = self.cast.model.generate(
                **inputs,
                max_new_tokens=self.args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.pad,
                use_cache=True,
            )
        output = seq[:, inputs["input_ids"].size(1) :]
        return self.tokenizer.batch_decode(output, skip_special_tokens=True), weights

    @torch.no_grad()
    def evaluate(self, rows):
        correct = 0
        counts = torch.zeros(len(self.cast.vectors), device=self.device, dtype=torch.long)
        for part in chunks(rows, self.args.batch):
            predictions, weights = self.predict(self.inputs(part))
            counts += torch.bincount(weights.argmax(-1), minlength=counts.numel())
            correct += sum(
                p.strip().casefold() == r.label.strip().casefold()
                for p, r in zip(predictions, part)
            )
        return 100 * correct / len(rows), counts.tolist()
