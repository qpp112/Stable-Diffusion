"""GroupNorm (+ bias, + SiLU) with a swappable backend, used by the UNet and the VAE.

* ``torch``  - the original module calls: ``gn(x + bias)`` then ``F.silu``. Bit-identical to the
               code before this module existed, so the diffusers parity results still hold.
* ``triton`` - the fused kernels in :mod:`sdscratch.kernels.groupnorm` (3 memory passes instead
               of up to 7). Used only where they apply: CUDA, NCHW-contiguous, affine GroupNorm,
               no autograd. Everything else silently takes the ``torch`` path.

Select it globally with :func:`set_norm_backend` (the pipeline does this from ``MemoryOptions.norm``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import groupnorm as _gn

NORM_BACKENDS = ("torch", "triton")
_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass
class NormConfig:
    backend: str = "torch"


_CFG = NormConfig()


def triton_available() -> bool:
    return _gn.HAS_TRITON and torch.cuda.is_available()


def set_norm_backend(backend: str = "torch") -> None:
    if backend not in NORM_BACKENDS:
        raise ValueError(f"norm backend must be one of {NORM_BACKENDS}")
    if backend == "triton" and not triton_available():
        warnings.warn("Triton or CUDA is not available; GroupNorm falls back to PyTorch", stacklevel=2)
    _CFG.backend = backend


def get_norm_backend() -> str:
    return _CFG.backend


def _fusable(x: torch.Tensor, gn: nn.GroupNorm, bias: Optional[torch.Tensor]) -> bool:
    return (_gn.HAS_TRITON and x.is_cuda and x.dim() == 4 and x.is_contiguous()
            and x.dtype in _FUSED_DTYPES and gn.affine
            and not (torch.is_grad_enabled() and (x.requires_grad or gn.weight.requires_grad
                                                  or (bias is not None and bias.requires_grad))))


def group_norm_act(x: torch.Tensor, gn: nn.GroupNorm, bias: Optional[torch.Tensor] = None,
                   silu: bool = False) -> torch.Tensor:
    """``silu?(gn(x + bias[:, :, None, None]))``.

    x: (N, C, H, W); gn: the module (its weights, groups and eps are used); bias: (N, C) or None.
    """
    if _CFG.backend == "triton" and _fusable(x, gn, bias):
        return _gn.triton_group_norm_act(x, gn.weight, gn.bias, bias, gn.num_groups, gn.eps, silu)
    if bias is not None:
        x = x + bias[:, :, None, None]
    x = gn(x)
    return F.silu(x) if silu else x


def reference_group_norm_act(x: torch.Tensor, gn: nn.GroupNorm, bias: Optional[torch.Tensor] = None,
                             silu: bool = False) -> torch.Tensor:
    """fp32 reference (used by tests and the kernel benchmark)."""
    xf = x.float()
    if bias is not None:
        xf = xf + bias.float()[:, :, None, None]
    y = F.group_norm(xf, gn.num_groups, gn.weight.float(), gn.bias.float(), gn.eps)
    return F.silu(y) if silu else y
