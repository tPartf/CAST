"""Capacity measurements that do not materialize full backbone updates."""

import torch


@torch.no_grad()
def effective_rank(layer):
    """Eqs. 19–20. The orthogonal QR factors preserve singular values."""
    b = layer.B * (layer.owner != 0)
    rb = torch.linalg.qr(b, mode="r").R
    ra = torch.linalg.qr(layer.A.T, mode="r").R
    sigma = torch.linalg.svdvals(rb @ ra.T)
    p = sigma / sigma.sum().clamp_min(torch.finfo(sigma.dtype).tiny)
    return torch.where(sigma.sum() > 0, (-torch.special.xlogy(p, p).sum()).exp(), 0.0)


@torch.no_grad()
def capacity(cast):
    ranks = torch.stack([effective_rank(layer) for layer in cast.layers.values()])
    return {
        "effective_rank": ranks.mean().item(),
        "ownership_bytes": sum(
            layer.owner.numel() * layer.owner.element_size() for layer in cast.layers.values()
        ),
        "vector_parameters": sum(v.numel() for v in cast.vectors),
    }
