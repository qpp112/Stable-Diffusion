"""Fused GroupNorm (+ per-channel bias, + SiLU) in Triton.

Why fuse? Every UNet ResBlock does

    h = h + emb[:, :, None, None]     # read h, write h
    h = group_norm(h)                 # read h (statistics), read h again, write h
    h = silu(h)                       # read h, write h

That is 4 reads and 3 writes of an activation-sized tensor for about one FLOP per byte, so
these ops are limited by DRAM bandwidth, not by compute. The fused version reads ``x`` twice
(statistics, then normalisation) and writes it once: 3 passes instead of 7.

Three kernels, for an NCHW-contiguous ``x`` (a group of sample n is then one contiguous run of
``C/G * H * W`` values starting at ``(n * G + g) * C/G * H * W``):

1. ``_gn_stats_kernel``   grid (N*G, chunks). Each program loads one chunk of ``BLOCK`` values of
   one group, adds the per-(n, c) bias, and writes the chunk's mean and
   M2 = sum (v - mean)^2. Two passes over registers, in fp32.
2. ``_gn_finalize_kernel`` grid (N*G,). Merges the chunks with Chan et al.'s parallel-variance
   formula, which avoids the cancellation of sum / sum-of-squares at 10^5 - 10^6 values per
   group. It then folds mean, 1/std, gamma, beta and the bias into one (scale, shift) pair
   per (n, c):  y = x * scale + shift.
3. ``_gn_apply_kernel``   grid (N*C, cdiv(H*W, BLOCK)). y = x * scale + shift, optionally SiLU,
   computed in fp32 and rounded once to the output dtype.

Other memory layouts (e.g. channels_last), CPU tensors and autograd fall back to PyTorch (see
``sdscratch.kernels.norm``). The op is registered with ``torch.library.custom_op`` so that
``torch.compile`` treats it as one opaque node instead of tracing into the launcher.
"""

from typing import Optional

import torch

try:  # Triton ships with the CUDA builds of PyTorch on Linux; CPU-only installs do without.
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on the install
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _gn_stats_kernel(x_ptr, bias_ptr, mean_ptr, m2_ptr,
                         C, HW, G, CG, group_size, num_chunks,
                         HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
        pid_g = tl.program_id(0)                       # n * G + g
        pid_c = tl.program_id(1)                       # chunk within the group
        n = pid_g // G
        g = pid_g % G
        base = pid_g.to(tl.int64) * group_size         # == (n * C + g * CG) * HW
        offs = pid_c * BLOCK + tl.arange(0, BLOCK)
        mask = offs < group_size
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            ch = g * CG + offs // HW
            b = tl.load(bias_ptr + n * C + ch, mask=mask, other=0.0).to(tl.float32)
            v = v + b
        cnt = tl.minimum(group_size - pid_c * BLOCK, BLOCK).to(tl.float32)
        mean = tl.sum(v, axis=0) / cnt
        d = tl.where(mask, v - mean, 0.0)
        m2 = tl.sum(d * d, axis=0)
        tl.store(mean_ptr + pid_g * num_chunks + pid_c, mean)
        tl.store(m2_ptr + pid_g * num_chunks + pid_c, m2)

    @triton.jit
    def _gn_finalize_kernel(mean_ptr, m2_ptr, gamma_ptr, beta_ptr, bias_ptr, scale_ptr, shift_ptr,
                            C, G, CG, group_size, num_chunks, eps,
                            HAS_BIAS: tl.constexpr, BLOCK_S: tl.constexpr,
                            BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr):
        pid = tl.program_id(0)                         # n * G + g
        n = pid // G
        g = pid % G
        row = pid * num_chunks
        # 1) group mean = count-weighted mean of the chunk means
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, num_chunks, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            km = k < num_chunks
            cnt = tl.minimum(group_size - k * BLOCK_S, BLOCK_S).to(tl.float32)
            mu = tl.load(mean_ptr + row + k, mask=km, other=0.0)
            acc += tl.where(km, cnt * mu, 0.0)
        gmean = tl.sum(acc, axis=0) / group_size
        # 2) M2 = sum_k [M2_k + n_k (mean_k - mean)^2]   (Chan, Golub & LeVeque)
        acc2 = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, num_chunks, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            km = k < num_chunks
            cnt = tl.minimum(group_size - k * BLOCK_S, BLOCK_S).to(tl.float32)
            mu = tl.load(mean_ptr + row + k, mask=km, other=0.0)
            m2 = tl.load(m2_ptr + row + k, mask=km, other=0.0)
            d = mu - gmean
            acc2 += tl.where(km, m2 + cnt * d * d, 0.0)
        var = tl.sum(acc2, axis=0) / group_size
        rstd = 1.0 / tl.sqrt(var + eps)
        # 3) fold mean, rstd, gamma, beta (and the bias) into one scale/shift per channel
        cl = tl.arange(0, BLOCK_C)
        cm = cl < CG
        c = g * CG + cl
        gamma = tl.load(gamma_ptr + c, mask=cm, other=1.0).to(tl.float32)
        beta = tl.load(beta_ptr + c, mask=cm, other=0.0).to(tl.float32)
        scale = gamma * rstd
        shift = beta - gmean * scale
        if HAS_BIAS:
            b = tl.load(bias_ptr + n * C + c, mask=cm, other=0.0).to(tl.float32)
            shift = shift + b * scale
        tl.store(scale_ptr + n * C + c, scale, mask=cm)
        tl.store(shift_ptr + n * C + c, shift, mask=cm)

    @triton.jit
    def _gn_apply_kernel(x_ptr, y_ptr, scale_ptr, shift_ptr, HW,
                         APPLY_SILU: tl.constexpr, BLOCK: tl.constexpr):
        pid_nc = tl.program_id(0)                      # n * C + c
        pid_s = tl.program_id(1)                       # block of H*W
        offs = pid_s * BLOCK + tl.arange(0, BLOCK)
        mask = offs < HW
        base = pid_nc.to(tl.int64) * HW
        s = tl.load(scale_ptr + pid_nc)
        t = tl.load(shift_ptr + pid_nc)
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        y = v * s + t
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


def block_sizes(C: int, HW: int, num_groups: int) -> dict:
    """Launch parameters for one call (kept separate so tests can check them on any machine)."""
    def p2(v: int) -> int:
        return 1 << max(0, (int(v) - 1).bit_length())

    cg = C // num_groups
    group_size = cg * HW
    block_s = max(128, min(4096, p2(group_size)))
    chunks = -(-group_size // block_s)
    block_a = max(64, min(2048, p2(HW)))
    return dict(group_size=group_size, cg=cg, block_s=block_s, chunks=chunks,
                block_k=max(16, min(1024, p2(chunks))), block_c=max(16, p2(cg)),
                block_a=block_a, apply_blocks=-(-HW // block_a))


def _launch(x: torch.Tensor, weight: torch.Tensor, beta: torch.Tensor, chan_bias: Optional[torch.Tensor],
            num_groups: int, eps: float, silu: bool) -> torch.Tensor:
    n, c, h, w = x.shape
    hw = h * w
    bs = block_sizes(c, hw, num_groups)
    dev = x.device
    mean = torch.empty((n * num_groups, bs["chunks"]), device=dev, dtype=torch.float32)
    m2 = torch.empty_like(mean)
    has_bias = chan_bias is not None
    bias_arg = chan_bias.reshape(n, c).contiguous() if has_bias else mean   # dummy pointer when unused
    _gn_stats_kernel[(n * num_groups, bs["chunks"])](
        x, bias_arg, mean, m2, c, hw, num_groups, bs["cg"], bs["group_size"], bs["chunks"],
        HAS_BIAS=has_bias, BLOCK=bs["block_s"], num_warps=8 if bs["block_s"] >= 2048 else 4)
    scale = torch.empty((n, c), device=dev, dtype=torch.float32)
    shift = torch.empty_like(scale)
    _gn_finalize_kernel[(n * num_groups,)](
        mean, m2, weight.contiguous(), beta.contiguous(), bias_arg, scale, shift,
        c, num_groups, bs["cg"], bs["group_size"], bs["chunks"], float(eps),
        HAS_BIAS=has_bias, BLOCK_S=bs["block_s"], BLOCK_K=bs["block_k"], BLOCK_C=bs["block_c"], num_warps=4)
    y = torch.empty_like(x)
    _gn_apply_kernel[(n * c, bs["apply_blocks"])](
        x, y, scale, shift, hw, APPLY_SILU=silu, BLOCK=bs["block_a"], num_warps=4)
    return y


def _register_custom_op():
    """Wrap the launcher as ``torch.ops.sdscratch.group_norm_act`` (opaque to torch.compile)."""
    try:
        from torch.library import custom_op
    except ImportError:            # PyTorch < 2.4: plain function (fine in eager mode)
        return _launch

    @custom_op("sdscratch::group_norm_act", mutates_args=())
    def group_norm_act_op(x: torch.Tensor, weight: torch.Tensor, beta: torch.Tensor,
                          chan_bias: Optional[torch.Tensor], num_groups: int, eps: float,
                          silu: bool) -> torch.Tensor:
        return _launch(x, weight, beta, chan_bias, num_groups, eps, silu)

    @group_norm_act_op.register_fake
    def _(x, weight, beta, chan_bias, num_groups, eps, silu):
        return torch.empty_like(x)

    return group_norm_act_op


triton_group_norm_act = _register_custom_op() if HAS_TRITON else None
