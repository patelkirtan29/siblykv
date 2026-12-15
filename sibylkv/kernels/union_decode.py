"""SibylKV union-gather decode attention (Triton).

One decode step, one layer. The shared prefix is paged ([num_pages, page, Hkv, D]); each sibling selects
pages (sel: bool [n, num_pages]). Only pages in the union of all selections are visited. For one KV head,
the query rows of all siblings and their GQA heads form one matrix (rows = sibling * g + head-in-group), so
QK^T and PV are tensor-core matmuls over a row tile, Hydragen-style. Each program handles one
(KV head, row tile, chunk of union pages); a per-row page mask restricts every row to its own pages
(attend="own", = topk_blk) or lets it see every union page (attend="union", = union_blk). Programs write
partial (out, lse) per chunk; the chunks are merged with a log-sum-exp reduction.

Returns out [n, Hq, D] fp32 and lse [n, Hq] fp32 (natural log); a row with no selected page gets
out = 0, lse = -inf, which sibylkv.attention.merge_partial treats as empty.

The list of pages to visit and the per-row hits come from sibylkv.paged.union_plan. By default union_decode
builds it itself (a nonzero, so a host sync); pass plan=union_plan(sel, attend) to build it once outside the
timed / CUDA-graph-captured call, or plan=union_plan(sel, attend, compact=False) for a fixed-size plan that
lists every page (graph-safe even when sel changes between replays; unselected pages are skipped in-kernel).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from sibylkv.paged import union_plan

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@triton.jit
def _union_decode_kernel(Q, KP, VP, U, S, O, L,
                         n_rows, n_union, prefix_len, g, sm_scale_log2,
                         s_qh, s_qr,
                         s_kp, s_kt, s_kh,
                         s_sr,
                         s_oh, s_or, s_oc,
                         s_lh, s_lr,
                         PAGE: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, CHUNK: tl.constexpr):
    h = tl.program_id(0)
    mt = tl.program_id(1)
    c = tl.program_id(2)
    rows = mt * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < n_rows
    sib = rows // g
    dd = tl.arange(0, D)
    tt = tl.arange(0, PAGE)

    q = tl.load(Q + h * s_qh + rows[:, None] * s_qr + dd[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    for j in range(0, CHUNK):
        u = c * CHUNK + j
        if u < n_union:
            pg = tl.load(U + u)
            hit = tl.load(S + sib * s_sr + u, mask=row_ok, other=0) != 0          # [BLOCK_M]
            if tl.max(hit.to(tl.int32), 0) > 0:                                  # some row of this tile uses it
                tok = pg * PAGE + tt
                tok_ok = tok < prefix_len
                k = tl.load(KP + pg * s_kp + tt[:, None] * s_kt + h * s_kh + dd[None, :],
                            mask=tok_ok[:, None], other=0.0)                     # [PAGE, D]
                v = tl.load(VP + pg * s_kp + tt[:, None] * s_kt + h * s_kh + dd[None, :],
                            mask=tok_ok[:, None], other=0.0)
                s = tl.dot(q, tl.trans(k)) * sm_scale_log2                       # [BLOCK_M, PAGE], log2 units
                s = tl.where(hit[:, None] & tok_ok[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp2(m_i - m_safe)
                p = tl.exp2(s - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new

    live = l_i > 0
    out = tl.where(live[:, None], acc / tl.where(live, l_i, 1.0)[:, None], 0.0)
    lse = tl.where(live, (m_i + tl.log2(tl.where(live, l_i, 1.0))) * 0.6931471805599453, float("-inf"))
    tl.store(O + h * s_oh + rows[:, None] * s_or + c * s_oc + dd[None, :], out, mask=row_ok[:, None])
    tl.store(L + h * s_lh + rows * s_lr + c, lse, mask=row_ok)



def union_decode(q, prefix, sel, scale=None, attend="own", chunk=32, block_m=64, plan=None):
    """q [n, Hq, D] (bf16/fp16), prefix: PagedPrefix, sel bool [n, num_pages] ->
    (out [n, Hq, D] fp32, lse [n, Hq] fp32). plan: optional (union, hits) from sibylkv.paged.union_plan(sel,
    attend); if given, it must have been built from this sel and attend (sel is then not read)."""
    if attend not in ("own", "union"):
        raise ValueError(f"attend must be 'own' or 'union', got {attend!r}")
    n, hq, d = q.shape
    num_pages, page, hkv, dk = prefix.k.shape
    if dk != d or hq % hkv:
        raise ValueError("head dims / GQA groups do not match")
    if d & (d - 1) or page & (page - 1) or page < 16:
        raise ValueError("head_dim and page must be powers of two, page >= 16")
    g = hq // hkv
    dev = q.device
    union, hits = union_plan(sel, attend) if plan is None else plan
    if union.numel() == 0:
        return torch.zeros(n, hq, d, device=dev), torch.full((n, hq), float("-inf"), device=dev)
    rows = n * g
    qr = q.view(n, hkv, g, d).permute(1, 0, 2, 3).reshape(hkv, rows, d).contiguous()
    n_chunks = triton.cdiv(union.numel(), chunk)
    o = torch.empty(hkv, rows, n_chunks, d, device=dev, dtype=torch.float32)
    l = torch.empty(hkv, rows, n_chunks, device=dev, dtype=torch.float32)
    sm = (scale if scale is not None else 1.0 / math.sqrt(d)) * LOG2E
    grid = (hkv, triton.cdiv(rows, block_m), n_chunks)
    _union_decode_kernel[grid](qr, prefix.k, prefix.v, union, hits, o, l,
                               rows, union.numel(), prefix.length, g, sm,
                               qr.stride(0), qr.stride(1),
                               prefix.k.stride(0), prefix.k.stride(1), prefix.k.stride(2),
                               hits.stride(0),
                               o.stride(0), o.stride(1), o.stride(2),
                               l.stride(0), l.stride(1),
                               PAGE=page, D=d, BLOCK_M=block_m, CHUNK=chunk)
    # merge the chunk partials (log-sum-exp)
    m = l.amax(-1, keepdim=True)
    m_safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
    w = torch.exp(l - m_safe)                                   # exp(-inf) = 0 for empty chunks
    den = w.sum(-1)
    out = (o * w.unsqueeze(-1)).sum(2) / den.clamp_min(1e-30).unsqueeze(-1)
    lse = torch.where(den > 0, m_safe.squeeze(-1) + torch.log(den.clamp_min(1e-30)),
                      torch.full_like(den, float("-inf")))
    out = out.view(hkv, n, g, d).permute(1, 0, 2, 3).reshape(n, hq, d)
    lse = lse.view(hkv, n, g).permute(1, 0, 2).reshape(n, hq)
    return out.contiguous(), lse.contiguous()
