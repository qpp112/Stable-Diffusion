"""Speed work: a fused Triton GroupNorm(+bias, +SiLU) kernel and W8A8 INT8 linear layers."""

from .groupnorm import HAS_TRITON
from .int8 import Int8Linear, module_bytes, quantize_per_row, quantize_unet_int8
from .norm import (
    NORM_BACKENDS,
    get_norm_backend,
    group_norm_act,
    reference_group_norm_act,
    set_norm_backend,
    triton_available,
)

__all__ = [
    "HAS_TRITON", "Int8Linear", "NORM_BACKENDS", "get_norm_backend", "group_norm_act", "module_bytes",
    "quantize_per_row", "quantize_unet_int8", "reference_group_norm_act", "set_norm_backend",
    "triton_available",
]
