"""SibylKV batched indexer (Triton): score the shared prefix once for all siblings.

scores[n, s] = sum_h w[n, h] * relu(qi[n, h] . ki[s])   (DSA lightning-indexer math, = indexer.indexer_scores)
With negative_slope > 0 the ReLU is a leaky ReLU, as in the trained RopeIndexer (sibylkv_exp.indexer_train).

Each program takes one tile of prefix keys and a block of siblings: the siblings' indexer heads form one
matrix (rows = sibling * Hi + head), so the dot products are a single tensor-core matmul against the key
tile, which is read from memory once per sibling block instead of once per sibling.

batched_index_page_scores fuses the same scan with a per-page max: it returns page_scores [n, num_pages]
(each page's best token score, = sibylkv.select.page_max(batched_index_scores(...), page)) and never writes
the [n, P] token scores. Page selection then runs top-k over num_pages entries (sibylkv.select.topk_pages)
instead of top-k over P tokens + token mask + pages_from_tokens.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _index_kernel(QI, W, KI, OUT, n, P, s_qn, s_qh, s_wn, s_kp, s_on,
                  HI: tl.constexpr, DI: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
                  NEG_SLOPE: tl.constexpr):
    pt = tl.program_id(0)
    nb = tl.program_id(1)
    sib = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    head = tl.arange(0, HI)
    dd = tl.arange(0, DI)
    pos = pt * BLOCK_P + tl.arange(0, BLOCK_P)
    sib_ok = sib < n
    pos_ok = pos < P
    rows_s = tl.reshape(sib[:, None] + 0 * head[None, :], (BLOCK_N * HI,))       # sibling of each row
    rows_h = tl.reshape(0 * sib[:, None] + head[None, :], (BLOCK_N * HI,))       # head of each row
    rows_ok = rows_s < n
    q = tl.load(QI + rows_s[:, None] * s_qn + rows_h[:, None] * s_qh + dd[None, :], mask=rows_ok[:, None], other=0.0)
    k = tl.load(KI + pos[:, None] * s_kp + dd[None, :], mask=pos_ok[:, None], other=0.0)
    w = tl.load(W + rows_s * s_wn + rows_h, mask=rows_ok, other=0.0)
    s = tl.dot(q, tl.trans(k))                                                    # [BLOCK_N*HI, BLOCK_P]
    s = tl.where(s > 0, s, s * NEG_SLOPE) * w[:, None]
    out = tl.sum(tl.reshape(s, (BLOCK_N, HI, BLOCK_P)), 1)                        # [BLOCK_N, BLOCK_P]
    tl.store(OUT + sib[:, None] * s_on + pos[None, :], out, mask=sib_ok[:, None] & pos_ok[None, :])


def batched_index_scores(qi, w, ki, block_p=128, negative_slope=0.0):
    """qi [n, Hi, Di] (bf16/fp16), w [n, Hi], ki [P, Di] -> scores [n, P] fp32. negative_slope 0 = ReLU."""
    n, hi, di = qi.shape
    P = ki.shape[0]
    if hi & (hi - 1) or di & (di - 1) or di < 16:
        raise ValueError("Hi and Di must be powers of two, Di >= 16")
    block_n = max(1, 64 // hi)                     # 64 query rows per tile
    qi, ki = qi.contiguous(), ki.contiguous().to(qi.dtype)
    w = w.float().contiguous()
    out = torch.empty(n, P, device=qi.device, dtype=torch.float32)
    grid = (triton.cdiv(P, block_p), triton.cdiv(n, block_n))
    _index_kernel[grid](qi, w, ki, out, n, P, qi.stride(0), qi.stride(1), w.stride(0), ki.stride(0), out.stride(0),
                        HI=hi, DI=di, BLOCK_N=block_n, BLOCK_P=block_p, NEG_SLOPE=float(negative_slope))
    return out


@triton.jit
def _index_page_max_kernel(QI, W, KI, OUT, n, P, num_pages, s_qn, s_qh, s_wn, s_kp, s_on,
                           HI: tl.constexpr, DI: tl.constexpr, BLOCK_N: tl.constexpr, PAGE: tl.constexpr,
                           PAGES_PER_PROG: tl.constexpr, NEG_SLOPE: tl.constexpr):
    pt = tl.program_id(0)
    nb = tl.program_id(1)
    sib = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    head = tl.arange(0, HI)
    dd = tl.arange(0, DI)
    pos = pt * (PAGES_PER_PROG * PAGE) + tl.arange(0, PAGES_PER_PROG * PAGE)
    sib_ok = sib < n
    pos_ok = pos < P
    rows_s = tl.reshape(sib[:, None] + 0 * head[None, :], (BLOCK_N * HI,))
    rows_h = tl.reshape(0 * sib[:, None] + head[None, :], (BLOCK_N * HI,))
    rows_ok = rows_s < n
    q = tl.load(QI + rows_s[:, None] * s_qn + rows_h[:, None] * s_qh + dd[None, :], mask=rows_ok[:, None], other=0.0)
    k = tl.load(KI + pos[:, None] * s_kp + dd[None, :], mask=pos_ok[:, None], other=0.0)
    w = tl.load(W + rows_s * s_wn + rows_h, mask=rows_ok, other=0.0)
    s = tl.dot(q, tl.trans(k))
    s = tl.where(s > 0, s, s * NEG_SLOPE) * w[:, None]
    tok = tl.sum(tl.reshape(s, (BLOCK_N, HI, PAGES_PER_PROG * PAGE)), 1)          # [BLOCK_N, tokens]
    tok = tl.where(pos_ok[None, :], tok, float("-inf"))                           # padding never wins
    if PAGES_PER_PROG == 1:
        tl.store(OUT + sib * s_on + pt, tl.max(tok, 1), mask=sib_ok)
    else:
        pm = tl.max(tl.reshape(tok, (BLOCK_N, PAGES_PER_PROG, PAGE)), 2)          # [BLOCK_N, PAGES_PER_PROG]
        pg = pt * PAGES_PER_PROG + tl.arange(0, PAGES_PER_PROG)
        tl.store(OUT + sib[:, None] * s_on + pg[None, :], pm, mask=sib_ok[:, None] & (pg < num_pages)[None, :])


def batched_index_page_scores(qi, w, ki, page, negative_slope=0.0, block_p=128):
    """qi [n, Hi, Di], w [n, Hi], ki [P, Di], page -> page_scores [n, ceil(P / page)] fp32: each page's max
    indexer score (= select.page_max(batched_index_scores(qi, w, ki, negative_slope=...), page)).
    page must be a power of two >= 16; each program covers max(1, block_p // page) pages."""
    n, hi, di = qi.shape
    P = ki.shape[0]
    if hi & (hi - 1) or di & (di - 1) or di < 16:
        raise ValueError("Hi and Di must be powers of two, Di >= 16")
    if page & (page - 1) or page < 16:
        raise ValueError("page must be a power of two >= 16")
    num_pages = -(-P // page)
    per_prog = max(1, block_p // page)
    block_n = max(1, 64 // hi)
    qi, ki = qi.contiguous(), ki.contiguous().to(qi.dtype)
    w = w.float().contiguous()
    out = torch.empty(n, num_pages, device=qi.device, dtype=torch.float32)
    grid = (triton.cdiv(num_pages, per_prog), triton.cdiv(n, block_n))
    _index_page_max_kernel[grid](qi, w, ki, out, n, P, num_pages, qi.stride(0), qi.stride(1), w.stride(0),
                                 ki.stride(0), out.stride(0), HI=hi, DI=di, BLOCK_N=block_n, PAGE=page,
                                 PAGES_PER_PROG=per_prog, NEG_SLOPE=float(negative_slope))
    return out
