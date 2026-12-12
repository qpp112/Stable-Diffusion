"""W8A8 dynamic INT8 quantization of the UNet's transformer linear layers.

Ampere GPUs such as the A30 and A100 have INT8 tensor cores (on the A30: 330 dense TOPS for
INT8 vs 165 TFLOPS for FP16) but no FP8. This module uses them through ``torch._int_mm``
(int8 x int8 -> int32 on cuBLASLt):

* weights: symmetric, per output channel, quantized once:   W ~= W_q * s_w[:, None]
* activations: symmetric, per token, quantized on the fly:  x ~= x_q * s_x[:, None]
* y = (x_q @ W_q^T) * s_x[:, None] * s_w[None, :] + b,  accumulated exactly in int32

Only the linear layers inside the ``SpatialTransformer`` blocks are converted (q/k/v/out
projections, GEGLU feed-forward, SDXL's linear proj_in/proj_out). They hold most of the SDXL
UNet's parameters and see thousands of tokens per call. The time-embedding MLPs (batch-sized
inputs), convolutions and norms stay in fp16.

Not bit-exact: the quality cost is measured (image PSNR against fp16) by
``scripts/benchmark_speed.py``.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

QMAX = 127


def quantize_per_row(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 quantization of each row of a 2-D tensor -> (int8 values, fp32 scales)."""
    amax = t.detach().abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-8)
    scale = amax / QMAX
    q = torch.round(t.float() / scale).clamp(-QMAX, QMAX).to(torch.int8)
    return q, scale.squeeze(-1)


def int8_matmul(x_q: torch.Tensor, w_q: torch.Tensor) -> torch.Tensor:
    """x_q (M, K) int8 @ w_q (N, K)^T int8 -> (M, N) int32 accumulators."""
    m, k = x_q.shape
    if x_q.is_cuda and m > 16 and k % 8 == 0 and w_q.shape[0] % 8 == 0:
        return torch._int_mm(x_q, w_q.t())
    # CPU / unsupported shape: exact emulation (float64 holds every int32 accumulator exactly)
    return (x_q.double() @ w_q.double().t()).to(torch.int32)


class Int8Linear(nn.Module):
    """Drop-in replacement for an inference-only ``nn.Linear``."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w_q, w_s = quantize_per_row(linear.weight.data)
        self.register_buffer("weight_q", w_q)
        self.register_buffer("weight_scale", w_s)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.data.clone())

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, W8A8"

    def dequantized_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (self.weight_q.float() * self.weight_scale[:, None]).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if x2.shape[0] <= 16:   # too few rows for the int8 GEMM: plain matmul on dequantized weights
            return F.linear(x, self.dequantized_weight(x.dtype), self.bias)
        x_q, x_s = quantize_per_row(x2)
        acc = int8_matmul(x_q, self.weight_q)
        y = acc.float() * x_s[:, None] * self.weight_scale[None, :]
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype).reshape(*lead, self.out_features)


def quantize_unet_int8(unet: nn.Module) -> int:
    """Replace every ``nn.Linear`` inside the UNet's SpatialTransformers. Returns how many."""
    from ..models.unet import SpatialTransformer

    count = 0
    for st in [m for m in unet.modules() if isinstance(m, SpatialTransformer)]:
        targets = [(name, mod) for name, mod in st.named_modules() if isinstance(mod, nn.Linear)]
        for name, mod in targets:
            parent_name, _, attr = name.rpartition(".")
            parent = st.get_submodule(parent_name) if parent_name else st
            setattr(parent, attr, Int8Linear(mod))
            count += 1
    return count


def module_bytes(module: nn.Module) -> int:
    """Bytes held by parameters and buffers (weights only, no activations)."""
    seen = set()
    total = 0
    for t in list(module.parameters()) + list(module.buffers()):
        if t is None or t.data_ptr() in seen and t.data_ptr() != 0:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
