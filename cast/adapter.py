"""One shared LoRA per projection, with a global budget across projections."""

import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def knee(scores):
    """Eqs. 8–12. Return the cutoff, including all ties at that value."""
    if not scores.numel():
        raise RuntimeError("No free LoRA-B slots remain")
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite probe displacement")
    y = scores.flatten().float().sort(descending=True).values
    if y[0] == 0:
        raise RuntimeError("No probe signal. Check gradients and precision.")
    if y[0] == y[-1]:
        return y[0]
    x = torch.linspace(0, 1, y.numel(), device=y.device)
    distance = (x + (y - y[-1]) / (y[0] - y[-1]) - 1).abs()
    return y[distance.argmax()]


class Projection(nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = scale
        device = base.weight.device
        a = torch.empty(rank, base.in_features, device=device)
        self.register_buffer("A", nn.init.kaiming_uniform_(a, a=math.sqrt(5)))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        self.register_buffer("owner", torch.zeros_like(self.B, dtype=torch.uint8))
        self.mode = None

    def forward(self, x):
        output = self.base(x)
        if self.mode is None:
            return output
        z = F.linear(x.float(), self.A)
        if isinstance(self.mode, int):
            # 0 probes idle entries, positive integers activate a single task.
            delta = F.linear(z, self.B * (self.owner == self.mode))
        else:
            # Each row of weights corresponds to one input. Slot 0 is always off.
            weights = F.pad(self.mode, (1, 0))
            mask = weights.index_select(1, self.owner.flatten().long())
            b = self.B * mask.view(-1, *self.B.shape)
            delta = torch.bmm(z, b.transpose(1, 2))
        return output + (self.scale * delta).to(output.dtype)


class CAST(nn.Module):
    def __init__(self, model, rank=32, scale=1.0, targets=("q_proj", "v_proj"), temperature=0.01):
        super().__init__()
        if rank <= 0 or temperature <= 0:
            raise ValueError("rank and temperature must be positive")
        self.model = model.eval().requires_grad_(False)
        self.temperature = temperature
        self.vectors = nn.ParameterList()
        self.layers = {}
        for name, layer in list(model.named_modules()):
            parent, _, key = name.rpartition(".")
            if isinstance(layer, nn.Linear) and key in targets:
                wrapper = Projection(layer, rank, scale)
                setattr(model.get_submodule(parent), key, wrapper)
                self.layers[name] = wrapper
        missing = set(targets) - {n.split(".")[-1] for n in self.layers}
        if not self.layers or missing:
            raise ValueError(f"Check projection names. Missing {missing}")

    @property
    def matrices(self):
        return [layer.B for layer in self.layers.values()]

    @contextmanager
    def activate(self, mode):
        previous = [layer.mode for layer in self.layers.values()]
        try:
            for layer in self.layers.values():
                layer.mode = mode
            yield
        finally:
            for layer, old in zip(self.layers.values(), previous):
                layer.mode = old

    @torch.no_grad()
    def features(self, **inputs):
        with self.activate(None):
            hidden = self.model.base_model(**inputs, use_cache=False).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        return (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)

    def route(self, features):
        vectors = torch.stack(list(self.vectors))
        return F.normalize(features.float()) @ F.normalize(vectors).T / self.temperature

    @torch.no_grad()
    def mask_gradients(self, task):
        for layer in self.layers.values():
            if layer.B.grad is not None:
                layer.B.grad.masked_fill_(layer.owner != task, 0)

    def allocate(self, centroid, probe):
        """Run a restricted probe, roll back even on failure, then commit ownership."""
        task = len(self.vectors) + 1
        if task > 255:
            raise RuntimeError("uint8 ownership supports at most 255 tasks")
        before = [b.detach().clone() for b in self.matrices]
        try:
            with self.activate(0):
                probe()
            with torch.no_grad():
                scores = [(b - old).abs() for b, old in zip(self.matrices, before)]
        finally:
            with torch.no_grad():
                for b, old in zip(self.matrices, before):
                    b.copy_(old)
            self.zero_grad(set_to_none=True)
        layers = list(self.layers.values())
        free = [layer.owner == 0 for layer in layers]
        pool = torch.cat([s[m] for s, m in zip(scores, free)])
        threshold = knee(pool)
        with torch.no_grad():
            for layer, s, m in zip(layers, scores, free):
                layer.owner.masked_fill_(m & (s >= threshold), task)
        self.vectors.requires_grad_(False)
        self.vectors.append(nn.Parameter(centroid.detach().float().clone()))
        count = int((pool >= threshold).sum())
        total = sum(b.numel() for b in self.matrices)
        return {
            "task": task,
            "threshold": threshold.item(),
            "allocated": count,
            "slots": total,
            "idle_fraction": (pool.numel() - count) / total,
        }

    def snapshot(self):
        return {
            "layers": {
                name: {k: getattr(layer, k).detach().cpu().clone() for k in ("A", "B", "owner")}
                for name, layer in self.layers.items()
            },
            "vectors": [v.detach().cpu().clone() for v in self.vectors],
        }

    @torch.no_grad()
    def restore(self, state):
        if self.layers.keys() != state["layers"].keys():
            raise ValueError("Incompatible adapter targets")
        for name, layer in self.layers.items():
            for k in ("A", "B", "owner"):
                value = state["layers"][name][k]
                if value.shape != getattr(layer, k).shape:
                    raise ValueError(f"Incompatible shape at {name}.{k}")
                getattr(layer, k).copy_(value)
        device = self.matrices[0].device
        self.vectors = nn.ParameterList(
            [nn.Parameter(v.to(device).clone(), requires_grad=False) for v in state["vectors"]]
        )
