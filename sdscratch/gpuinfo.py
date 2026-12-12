"""Datasheet peaks used to put measured speeds in context (roofline-style percentages).

Values are dense (no sparsity) FP16 tensor-core TFLOP/s, INT8 tensor-core TOP/s and DRAM GB/s from
NVIDIA's datasheets. Unknown GPUs return None; the scripts accept --peak-tflops / --peak-gbps instead.
"""

from __future__ import annotations

from typing import Optional, Tuple

# (substring of torch.cuda.get_device_name, fp16 TFLOP/s, int8 TOP/s, GB/s); first match wins
_PEAKS = [
    ("A30", 165.0, 330.0, 933.0),
    ("A100-SXM4-80GB", 312.0, 624.0, 2039.0),
    ("A100 80GB PCIe", 312.0, 624.0, 1935.0),
    ("A100", 312.0, 624.0, 1555.0),            # 40 GB SXM4 / PCIe
    ("V100-PCIE", 112.0, None, 900.0),
    ("V100", 125.0, None, 900.0),              # SXM2; Volta has no INT8 tensor cores
    ("L40S", 362.0, 733.0, 864.0),
]


def gpu_peaks(name: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """-> (fp16 TFLOP/s, int8 TOP/s, DRAM GB/s) for a device name, or Nones if unknown."""
    for key, fp16, int8, gbps in _PEAKS:
        if key.lower() in name.lower():
            return fp16, int8, gbps
    return None, None, None
