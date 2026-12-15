"""Fused log-sum-exp merge of W attention partials (Triton): one launch instead of merge_many's ~8.

fused_lse_merge(outs [W, n, Hq, D], lses [W, n, Hq]) -> (out [n, Hq, D] fp32, lse [n, Hq] fp32), the same math
as sibylkv.attention.merge_many:

    m = max_w lse_w,  wt_w = exp(lse_w - m) (0 where lse_w = -inf),  out = sum_w wt_w out_w / sum_w wt_w,
    lse = m + log(sum_w wt_w)

A row whose lse is -inf on every partial (no shard holds any of that sibling's pages) gives out 0 and lse -inf,
as merge_many does. Each program owns BLOCK_R (sibling, head) rows and reads every partial once; W is a
compile-time constant (the loop is unrolled). outs may be a strided view, e.g. buf[..., :-1] of the packed
all-gather buffer [W, n, Hq, D+1] (sibylkv.sharded.gather_partials), so no copy is needed before the merge.
The launch has no host sync and is CUDA-graph safe.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _lse_merge_kernel(O, L, OUT, LSE, R, s_ow, s_or, s_lw, s_lr, s_out,
                      W: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < R
    cols = tl.arange(0, BLOCK_D)
    omask = rmask[:, None] & (cols < D)[None, :]
    m = tl.full([BLOCK_R], float("-inf"), tl.float32)
    for w in tl.static_range(W):
        lw = tl.load(L + w * s_lw + rows * s_lr, mask=rmask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, lw)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    den = tl.zeros([BLOCK_R], tl.float32)
    acc = tl.zeros([BLOCK_R, BLOCK_D], tl.float32)
    for w in tl.static_range(W):
        lw = tl.load(L + w * s_lw + rows * s_lr, mask=rmask, other=float("-inf")).to(tl.float32)
        wt = tl.where(lw == float("-inf"), 0.0, tl.exp(lw - m_safe))
        ow = tl.load(O + w * s_ow + rows[:, None] * s_or + cols[None, :], mask=omask, other=0.0).to(tl.float32)
        acc += ow * wt[:, None]
        den += wt
    out = acc / tl.maximum(den, 1e-30)[:, None]
    lse = tl.where(den > 0, m_safe + tl.log(tl.maximum(den, 1e-30)), float("-inf"))
    tl.store(OUT + rows[:, None] * s_out + cols[None, :], out, mask=omask)
    tl.store(LSE + rows, lse, mask=rmask)


def _rows(x):
    """View x [W, n, Hq, *rest] as rows [W, n*Hq, *rest] without copying when its strides allow it.
    -> (x, stride between partials, stride between rows)."""
    n, hq = x.shape[1:3]
    if x.dim() == 4 and x.shape[3] > 1 and x.stride(3) != 1:
        x = x.contiguous()
    if hq == 1:
        return x, x.stride(0), x.stride(1)
    if n > 1 and x.stride(1) != hq * x.stride(2):
        x = x.contiguous()
    return x, x.stride(0), x.stride(2)


def fused_lse_merge(outs: torch.Tensor, lses: torch.Tensor):
    """outs [W, n, Hq, D] (fp32/bf16/fp16, CUDA), lses [W, n, Hq] -> (out [n, Hq, D] fp32, lse [n, Hq] fp32),
    equal to sibylkv.attention.merge_many(outs, lses)."""
    if outs.dim() != 4 or lses.shape != outs.shape[:3]:
        raise ValueError(f"expected outs [W, n, Hq, D] and lses [W, n, Hq], got {tuple(outs.shape)}, "
                         f"{tuple(lses.shape)}")
    if not outs.is_cuda or lses.device != outs.device:
        raise ValueError("fused_lse_merge needs both inputs on the same CUDA device (use merge_many on CPU)")
    w, n, hq, d = outs.shape
    r = n * hq
    out = torch.empty(n, hq, d, device=outs.device, dtype=torch.float32)
    lse = torch.empty(n, hq, device=outs.device, dtype=torch.float32)
    if r == 0 or d == 0:
        return out.zero_(), lse.fill_(float("-inf"))
    o, s_ow, s_or = _rows(outs)
    lv, s_lw, s_lr = _rows(lses)
    block_d = triton.next_power_of_2(d)
    block_r = max(1, min(64, 2048 // block_d))
    _lse_merge_kernel[(triton.cdiv(r, block_r),)](o, lv, out, lse, r, s_ow, s_or, s_lw, s_lr, d,
                                                 W=w, D=d, BLOCK_R=block_r, BLOCK_D=block_d)
    return out, lse
