"""SibylKV part 3: shard the prefix KV by token range across d GPUs and merge
partial attention with a log-sum-exp reduce-scatter. The KV never moves.

Per decode step (per layer), each shard r holding prefix tokens [lo_r, hi_r):
  1. batched indexer over its slice                      (one scan per shard)
  2. local top-k candidates -> all-gather (scores, idx)  (n*k*12 bytes per shard)
     -> every shard knows each sibling's GLOBAL top-k
  3. union gather + masked attention on its slice        -> partial (out, lse)
  4. LSE reduce-scatter: all-reduce MAX of lse, rescale, reduce-scatter SUM of
     (out*w, w); GPU r ends up owning siblings [r*n/d, (r+1)*n/d)
     (n*Hq*(D+1)*4 bytes, i.e. kilobytes)

NOTE on step 2: the design doc says each shard "runs parts 1 and 2 on its
slice". A purely local top-k per shard would NOT reproduce the single-GPU
top-k (outputs would differ), so this exchanges the k local candidates per
sibling to recover the exact global top-k. This is our interpretation.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from .attention import _acc, _safe_exp, merge_many
from .indexer import indexer_scores
from .sparse import union_gather_sparse


def shard_bounds(length: int, d: int, align: int = 1):
    """d contiguous token ranges covering [0, length). With align = the KV block size, every boundary
    falls on a block boundary, so no block is split between two shards."""
    edges = [min(length, round(i * length / d / align) * align) for i in range(d)] + [length]
    return list(zip(edges[:-1], edges[1:]))


def _local_candidates(qi, w, ki_local, offset, topk):
    s = indexer_scores(qi, w, ki_local)
    vals, idx = s.topk(min(topk, s.shape[-1]), dim=-1)
    return vals, idx + offset


def _global_mask(cand_vals, cand_idx, topk, lo, hi):
    """cand_* [n, P] (all shards' candidates) -> local mask [n, hi-lo] of the
    tokens in this slice that are in each sibling's global top-k."""
    sel = cand_idx.gather(1, cand_vals.topk(min(topk, cand_vals.shape[1]), dim=-1).indices)
    mask = torch.zeros(cand_idx.shape[0], hi - lo, dtype=torch.bool, device=cand_idx.device)
    inside = (sel >= lo) & (sel < hi)
    rows = torch.arange(sel.shape[0], device=sel.device)[:, None].expand_as(sel)
    mask[rows[inside], sel[inside] - lo] = True
    return mask


def shard_partials(q, k, v, mask, d, block_size=64):
    """Union gather on each of d token-range shards, given every sibling's GLOBAL selection mask [n, L]
    (e.g. saved real selections). Shards start on block boundaries, so together they load exactly the
    unsharded union. Returns [(out, lse, stats, (lo, hi))] per shard; merge_many over the partials
    reproduces the unsharded union gather. A shard no sibling selected from yields an empty partial
    (lse = -inf), which the merge ignores."""
    parts = []
    for lo, hi in shard_bounds(k.shape[1], d, block_size):
        o, l, s = union_gather_sparse(q, k[:, lo:hi], v[:, lo:hi], mask[:, lo:hi], block_size)
        parts.append((o, l, s, (lo, hi)))
    return parts


def sharded_decode_simulated(q, k, v, qi, w, ki, topk, d, block_size=64):
    """Single-process emulation over d virtual shards (correctness / analysis).
    Returns (out [n,Hq,D], lse [n,Hq], stats)."""
    bounds = shard_bounds(k.shape[1], d)
    cands = [_local_candidates(qi, w, ki[lo:hi], lo, topk) for lo, hi in bounds]
    cv, ci = torch.cat([c[0] for c in cands], 1), torch.cat([c[1] for c in cands], 1)
    outs, lses, blocks = [], [], []
    for lo, hi in bounds:
        mask = _global_mask(cv, ci, topk, lo, hi)
        o, l, s = union_gather_sparse(q, k[:, lo:hi], v[:, lo:hi], mask, block_size)
        outs.append(o)
        lses.append(l)
        blocks.append(s["blocks_fetched"])
    out, lse = merge_many(torch.stack(outs), torch.stack(lses))
    n, hq, dh = q.shape
    stats = dict(blocks_fetched_per_shard=blocks,
                 bytes_candidates=d * n * min(topk, max(hi - lo for lo, hi in bounds)) * 12,
                 bytes_merge=n * hq * (dh + 1) * 4)
    return out, lse, stats


def lse_reduce_scatter(out, lse, group=None):
    """Exact LSE merge of per-rank partials, scattered by sibling.
    out [n,Hq,D], lse [n,Hq] on every rank -> (out_own, lse_own, slice) for the
    siblings this rank owns. n is padded up to a multiple of world size."""
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    n, hq, dh = out.shape
    m = lse.clone()
    dist.all_reduce(m, op=dist.ReduceOp.MAX, group=group)
    wgt = _safe_exp(lse, m)
    payload = torch.cat([(_acc(out) * wgt.unsqueeze(-1)).reshape(n, -1), wgt], dim=1)
    per = -(-n // world)
    if per * world != n:
        payload = torch.nn.functional.pad(payload, (0, 0, 0, per * world - n))
    own = torch.empty(per, payload.shape[1], dtype=payload.dtype, device=payload.device)
    try:
        dist.reduce_scatter_tensor(own, payload, op=dist.ReduceOp.SUM, group=group)
    except (RuntimeError, NotImplementedError, AttributeError):
        # gloo has no reduce_scatter: fall back to all-reduce + slice (same result)
        dist.all_reduce(payload, op=dist.ReduceOp.SUM, group=group)
        own = payload[rank * per : (rank + 1) * per]
    sl = slice(rank * per, min((rank + 1) * per, n))
    own = own[: sl.stop - sl.start]
    num, den = own[:, : hq * dh].view(-1, hq, dh), own[:, hq * dh :]
    return num / den.clamp_min(1e-30).unsqueeze(-1), m[sl] + torch.log(den), sl


def gather_partials(out, lse, group=None, buf=None):
    """All-gather every rank's attention partial in ONE collective.
    out [n,Hq,D], lse [n,Hq] (natural log; -inf = empty partial) on every rank ->
    (outs [W,n,Hq,D], lses [W,n,Hq]) in the accumulation dtype (fp32, or fp64 for fp64 input), identical
    on every rank. out and lse travel packed as one [n, Hq, D+1] buffer, so the step costs a single
    all-gather of W*n*Hq*(D+1)*4 bytes. gloo builds without all_gather_into_tensor fall back to the list
    all_gather (same result). buf: optional preallocated [W, n, Hq, D+1] receive buffer in that dtype (e.g. a
    CUDA-graph input); the returned views then alias it."""
    world = dist.get_world_size(group)
    o = _acc(out)
    payload = torch.cat([o, lse.to(o.dtype).unsqueeze(-1)], dim=-1).contiguous()
    gathered = torch.empty((world, *payload.shape), dtype=payload.dtype, device=payload.device) if buf is None else buf
    try:
        dist.all_gather_into_tensor(gathered, payload, group=group)
    except (RuntimeError, NotImplementedError, AttributeError):
        parts = [torch.empty_like(payload) for _ in range(world)]
        dist.all_gather(parts, payload, group=group)
        if buf is None:
            gathered = torch.stack(parts)
        else:
            torch.stack(parts, out=gathered)
    return gathered[..., :-1], gathered[..., -1]


def merge_partials(outs, lses, fused=False):
    """merge_many(outs [W,n,Hq,D], lses [W,n,Hq]), or with fused=True the one-launch Triton kernel
    (sibylkv.kernels.lse_merge.fused_lse_merge, same result in fp32). The fused path needs CUDA and a non-fp64
    input; anything else (CPU, fp64) always uses merge_many."""
    if fused and outs.is_cuda and outs.dtype != torch.float64:
        from .kernels.lse_merge import fused_lse_merge
        return fused_lse_merge(outs, lses)
    return merge_many(outs, lses)


def lse_all_gather_merge(out, lse, group=None, fused=False):
    """Exact LSE merge of per-rank partials, replicated on every rank: gather_partials + merge_many.
    Alternative to lse_reduce_scatter: one all-gather instead of an all-reduce(max) plus a
    reduce-scatter. The payload is only kilobytes, so the collective is latency-bound and one call beats
    two; every rank ends with all siblings' (out [n,Hq,D], lse [n,Hq]), at the price of a W-way merge
    done redundantly on each rank. Empty partials (lse = -inf, e.g. a sibling that selected nothing on
    that rank's shard) are ignored by the merge. fused=True merges with the Triton kernel on CUDA
    (merge_partials); CPU always uses merge_many."""
    return merge_partials(*gather_partials(out, lse, group), fused=fused)


def sharded_decode(q, k_local, v_local, qi, w, ki_local, offset, topk, block_size=64, group=None):
    """Distributed version: this rank holds prefix tokens [offset, offset+L_r).
    q/qi/w (all siblings' queries) are replicated. Returns the owned siblings'
    (out, lse, slice)."""
    world = dist.get_world_size(group)
    vals, idx = _local_candidates(qi, w, ki_local, offset, topk)
    # pad to a common candidate count so all_gather shapes match
    kmax = topk
    if vals.shape[1] < kmax:
        pad = kmax - vals.shape[1]
        vals = torch.nn.functional.pad(vals, (0, pad), value=float("-inf"))
        idx = torch.nn.functional.pad(idx, (0, pad), value=-1)
    gv = [torch.empty_like(vals) for _ in range(world)]
    gi = [torch.empty_like(idx) for _ in range(world)]
    dist.all_gather(gv, vals.contiguous(), group=group)
    dist.all_gather(gi, idx.contiguous(), group=group)
    cv, ci = torch.cat(gv, 1), torch.cat(gi, 1)
    lo, hi = offset, offset + k_local.shape[1]
    mask = _global_mask(cv, ci, topk, lo, hi)
    out, lse, _ = union_gather_sparse(q, k_local, v_local, mask, block_size)
    return lse_reduce_scatter(out, lse, group)
