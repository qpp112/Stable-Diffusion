"""Tests for the speed work: fused GroupNorm, INT8 linears, torch.compile options.

CPU tests run everywhere (CI included). Tests marked ``cuda`` need a GPU with Triton and are skipped
otherwise; on HPC3 run ``pytest -q tests/test_kernels.py`` inside a GPU job.
"""

import contextlib
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn  # noqa: E402

from sdscratch.kernels import (  # noqa: E402
    Int8Linear,
    group_norm_act,
    quantize_per_row,
    quantize_unet_int8,
    reference_group_norm_act,
    set_norm_backend,
    triton_available,
)
from sdscratch.kernels.groupnorm import block_sizes  # noqa: E402
from sdscratch.kernels.int8 import int8_matmul, module_bytes  # noqa: E402
from sdscratch.models import UNetModel  # noqa: E402
from sdscratch.pipeline import MemoryOptions  # noqa: E402

cuda = pytest.mark.skipif(not triton_available(), reason="needs a CUDA GPU with Triton")

# GroupNorm inputs seen in the real models, plus awkward ones (odd H*W, one chunk, many chunks)
GN_CASES = [
    ((2, 320, 64, 64), 32, 1e-5, True),     # SD 1.5 level 0 ResBlock
    ((2, 1280, 8, 8), 32, 1e-5, True),      # SD 1.5 level 3: tiny H*W
    ((2, 2560, 32, 32), 32, 1e-5, False),   # SDXL decoder skip-concat: 80 channels per group
    ((1, 512, 37, 53), 32, 1e-6, False),    # VAE-like, odd sizes -> masked tails everywhere
    ((3, 64, 5, 7), 8, 1e-6, True),         # 280 values per group -> one partial chunk
    ((1, 128, 256, 256), 32, 1e-6, False),  # 262,144 values per group -> 64 chunks
]


def _gn(c, groups, eps, device, dtype):
    torch.manual_seed(1)
    gn = nn.GroupNorm(groups, c, eps=eps).to(device, dtype)
    with torch.no_grad():
        gn.weight.copy_((torch.rand(c) + 0.5).to(device, dtype))
        gn.bias.copy_((torch.randn(c) * 0.1).to(device, dtype))
    return gn


# ------------------------------------------------------------------------------------- CPU tests
def test_torch_backend_is_the_original_module_math():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 9, 11)
    b = torch.randn(2, 64)
    gn = _gn(64, 32, 1e-5, "cpu", torch.float32)
    set_norm_backend("torch")
    assert torch.equal(group_norm_act(x, gn, b, silu=True), nn.functional.silu(gn(x + b[:, :, None, None])))
    assert torch.equal(group_norm_act(x, gn), gn(x))


def test_triton_backend_falls_back_on_cpu():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 9, 11)
    gn = _gn(64, 32, 1e-5, "cpu", torch.float32)
    with pytest.warns(UserWarning) if not triton_available() else contextlib.nullcontext():
        set_norm_backend("triton")
    try:
        assert torch.equal(group_norm_act(x, gn, silu=True), nn.functional.silu(gn(x)))
    finally:
        set_norm_backend("torch")


def test_block_sizes_cover_every_element():
    for (n, c, h, w), groups, _, _ in GN_CASES:
        bs = block_sizes(c, h * w, groups)
        assert bs["chunks"] * bs["block_s"] >= bs["group_size"] > (bs["chunks"] - 1) * bs["block_s"]
        assert bs["block_k"] >= 16 and bs["block_c"] >= bs["cg"]
        assert bs["apply_blocks"] * bs["block_a"] >= h * w
        for k in ("block_s", "block_k", "block_c", "block_a"):
            assert bs[k] & (bs[k] - 1) == 0, k            # Triton block sizes must be powers of two


def test_chunked_variance_merge_matches_two_pass():
    """The finalize kernel's math (Chan et al.) on the stats kernel's chunking, in float64."""
    torch.manual_seed(0)
    v = torch.randn(10_000, dtype=torch.float64) * 3 + 1000.0   # large mean: sum-of-squares would cancel
    block = 4096
    chunks = v.split(block)
    cnt = torch.tensor([len(c) for c in chunks], dtype=torch.float64)
    mu = torch.stack([c.mean() for c in chunks])
    m2 = torch.stack([((c - c.mean()) ** 2).sum() for c in chunks])
    gmean = (cnt * mu).sum() / v.numel()
    var = (m2 + cnt * (mu - gmean) ** 2).sum() / v.numel()
    assert torch.allclose(gmean, v.mean()) and torch.allclose(var, v.var(unbiased=False))


def test_int8_quantization_roundtrip_and_matmul():
    torch.manual_seed(0)
    w = torch.randn(64, 96)
    q, s = quantize_per_row(w)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    assert ((q.float() * s[:, None] - w).abs() <= s[:, None] / 2 + 1e-6).all()   # half a step at most
    a = torch.randint(-127, 128, (40, 96), dtype=torch.int8)
    exact = a.long() @ q.long().t()
    assert torch.equal(int8_matmul(a, q).long(), exact)


def test_int8_linear_close_to_float():
    torch.manual_seed(0)
    lin = nn.Linear(256, 128)
    x = torch.randn(4, 50, 256)
    q = Int8Linear(lin)
    y, ref = q(x), lin(x)
    assert y.shape == ref.shape
    assert ((y - ref).norm() / ref.norm()).item() < 0.02
    assert torch.allclose(q(x[:1, :3]), lin(x[:1, :3]), rtol=0.05, atol=0.05)   # <= 16 rows: dequantized path


def test_quantize_unet_replaces_only_transformer_linears():
    from tests.test_models import TINY_UNET, TINY_UNET_XL

    for cfg in (TINY_UNET, TINY_UNET_XL):
        torch.manual_seed(0)
        unet = UNetModel(cfg).eval()
        x = torch.randn(2, 4, 16, 16)
        ctx = torch.randn(2, 77, cfg.context_dim)
        y = torch.randn(2, cfg.adm_in_channels) if cfg.adm_in_channels else None
        t = torch.tensor([10.0, 500.0])
        with torch.no_grad():
            ref = unet(x, t, ctx, y)
            before = module_bytes(unet)
            n = quantize_unet_int8(unet)
            out = unet(x, t, ctx, y)
        assert n > 0 and module_bytes(unet) < before
        assert isinstance(unet.time_embed[0], nn.Linear) and not isinstance(unet.time_embed[0], Int8Linear)
        assert ((out - ref).norm() / ref.norm()).item() < 0.05


def test_compile_options_are_validated():
    from tests.test_models import TINY_SD15, tiny_pipeline

    pipe = tiny_pipeline(TINY_SD15)
    with pytest.raises(ValueError, match="offload"):
        pipe.set_memory_options(MemoryOptions(compile="default", offload="model"))
    with pytest.raises(ValueError, match="compile"):
        pipe.set_memory_options(MemoryOptions(compile="fastest"))
    with pytest.raises(ValueError, match="compile_scope"):
        pipe.set_memory_options(MemoryOptions(compile="default", compile_scope="half"))
    pipe.set_memory_options(MemoryOptions(quantize="int8"))
    with pytest.raises(ValueError, match="INT8"):
        pipe.set_memory_options(MemoryOptions())


# ------------------------------------------------------------------------------------ GPU tests
@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("case", GN_CASES, ids=[f"{s[0]}x{s[1]}x{s[2]}x{s[3]}" for s, *_ in GN_CASES])
def test_triton_group_norm_matches_reference(case, dtype):
    shape, groups, eps, has_bias = case
    n, c, h, w = shape
    torch.manual_seed(0)
    x = (torch.randn(shape) * 2 + 0.5).to("cuda", dtype)
    gn = _gn(c, groups, eps, "cuda", dtype)
    b = torch.randn(n, c).to("cuda", dtype) if has_bias else None
    tol = {torch.float32: 2e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]
    set_norm_backend("triton")
    try:
        for silu in (False, True):
            with torch.no_grad():
                out = group_norm_act(x, gn, b, silu=silu)
            ref = reference_group_norm_act(x, gn, b, silu=silu)
            assert out.dtype == dtype and out.shape == x.shape
            err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
            assert err < tol, (silu, err)
    finally:
        set_norm_backend("torch")


@cuda
def test_triton_group_norm_falls_back_for_channels_last_and_autograd():
    x = torch.randn(2, 64, 8, 8, device="cuda").contiguous(memory_format=torch.channels_last)
    gn = _gn(64, 32, 1e-5, "cuda", torch.float32)
    set_norm_backend("triton")
    try:
        with torch.no_grad():
            assert torch.allclose(group_norm_act(x, gn, silu=True), nn.functional.silu(gn(x)))
        xg = torch.randn(2, 64, 8, 8, device="cuda", requires_grad=True)
        group_norm_act(xg, gn, silu=True).sum().backward()    # autograd path -> PyTorch ops
        assert xg.grad is not None
    finally:
        set_norm_backend("torch")


@cuda
def test_int8_linear_on_gpu_uses_int_mm():
    torch.manual_seed(0)
    lin = nn.Linear(640, 1280).to("cuda", torch.float16)
    x = torch.randn(2, 1024, 640, device="cuda", dtype=torch.float16)
    q = Int8Linear(lin)
    with torch.no_grad():
        y, ref = q(x), lin(x)
    assert y.dtype == torch.float16
    assert ((y.float() - ref.float()).norm() / ref.float().norm()).item() < 0.02


@cuda
@pytest.mark.parametrize("opts", [dict(norm="triton"), dict(compile="default"),
                                  dict(compile="default", compile_scope="full"),
                                  dict(compile="reduce-overhead", norm="triton")],
                         ids=["triton", "compile-blocks", "compile-full", "cudagraphs+triton"])
def test_speed_options_keep_the_result_on_gpu(opts):
    from sdscratch.models import AutoencoderKL, CLIPTextModel
    from sdscratch.loader import Components
    from sdscratch.pipeline import StableDiffusion
    from tests.test_models import TINY_SDXL, FakeTokenizer

    torch.manual_seed(0)
    spec = TINY_SDXL
    comps = Components(spec, UNetModel(spec.unet).eval(), AutoencoderKL(spec.vae).eval(),
                       [CLIPTextModel(c).eval() for c in spec.text_encoders])
    pipe = StableDiffusion(comps, FakeTokenizer(), "cuda", torch.float32)
    # fp32 without TF32, so differences come only from reordered arithmetic. Inductor's fused kernels
    # reduce in a different order than eager PyTorch: ~1.2e-3 after 4 steps was seen on an A30.
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    tol = 5e-3 if "compile" in opts else 1e-3
    try:
        ref = pipe("a red cube", negative_prompt="blurry", steps=4, seed=3, progress=False).latents
        pipe.set_memory_options(MemoryOptions(**opts))
        for _ in range(2):    # second call replays the compiled graph / CUDA graph
            out = pipe("a red cube", negative_prompt="blurry", steps=4, seed=3, progress=False).latents
            err = ((out - ref).abs().max() / ref.abs().max()).item()
            assert err < tol, (opts, err)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        pipe.set_memory_options(MemoryOptions())
