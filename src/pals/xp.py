"""Minimal backend-neutral array helpers for call sites that post-process model outputs.

On MLX arrays every helper calls exactly the mx function the call site used before (so MLX results are
unchanged bit for bit); on torch tensors (HF backend) it calls the torch equivalent."""
from __future__ import annotations

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None


def is_mx(x) -> bool:
    return mx is not None and isinstance(x, mx.array)


def _hf(lm) -> bool:
    return getattr(lm, "backend", "mlx") == "hf"


def logsumexp(x):
    """logsumexp over all elements (mx.logsumexp(x) semantics)."""
    if is_mx(x):
        return mx.logsumexp(x)
    import torch
    return torch.logsumexp(x.reshape(-1), dim=0)


def exp(x):
    if is_mx(x):
        return mx.exp(x)
    import torch
    return torch.exp(x)


def index_array(lm, ids):
    """Integer index array for gathering vocabulary entries of this lm's outputs."""
    if _hf(lm):
        import torch
        return torch.as_tensor(list(ids), dtype=torch.long, device=lm.device)
    return mx.array(ids)


def asarray(lm, a):
    """numpy -> backend array (mx.array, or a torch tensor on the lm's device)."""
    if _hf(lm):
        import torch
        return torch.as_tensor(np.asarray(a), device=lm.device)
    return mx.array(a)


def to_numpy(x) -> np.ndarray:
    if is_mx(x):
        return np.array(x)
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)
