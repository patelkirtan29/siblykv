"""Decode-step attention primitives (reference PyTorch implementations).

Shapes used throughout SibylKV, for ONE layer and ONE decode step:
  q        [n, Hq, D]        one query token per sibling
  K, V     [Hkv, L, D]       shared prefix KV (stored once for the group)
  Ks, Vs   [n, Hkv, S, D]    each sibling's own suffix KV
  out      [n, Hq, D]
  lse      [n, Hq]           log-sum-exp of the attention logits (fp32)

Every partial result carries its LSE so partials over disjoint key sets can be
merged exactly (`merge_partial`), which is what both the prefix/suffix split
and the cross-GPU reduce-scatter rely on.
"""
from __future__ import annotations

import math

import torch

NEG_INF = float("-inf")


def _acc(x):
    """Accumulation dtype: fp32, or fp64 if the input already is."""
    return x if x.dtype == torch.float64 else x.float()


def _safe_exp(a, b):
    """exp(a - b), with 0 where b is -inf (empty partials)."""
    return torch.where(torch.isneginf(b), torch.zeros_like(a), torch.exp(a - b))


def gqa_logits(q, k, scale=None):
    """q [n,Hq,D] against shared k [Hkv,T,D] -> logits [n,Hq,T] (fp32).
    All siblings' queries go through ONE matmul against the shared keys
    (the Hydragen inter-sequence batching trick)."""
    n, hq, d = q.shape
    hkv = k.shape[0]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    qg = _acc(q).view(n, hkv, hq // hkv, d)
    return (torch.einsum("nhgd,htd->nhgt", qg, _acc(k)) * scale).reshape(n, hq, -1)


def gqa_apply(p, v):
    """probs p [n,Hq,T] times shared v [Hkv,T,D] -> [n,Hq,D] (fp32)."""
    n, hq, t = p.shape
    hkv = v.shape[0]
    return torch.einsum("nhgt,htd->nhgd", p.view(n, hkv, hq // hkv, t), _acc(v)).reshape(n, hq, -1)


def masked_attention(q, k, v, mask=None, scale=None):
    """Attention of every sibling's query over shared k/v, optionally restricted
    per sibling by `mask` [n, T] (True = attend). Siblings with an all-False
    mask get out=0, lse=-inf (an empty partial that merges as a no-op)."""
    logits = gqa_logits(q, k, scale)
    if mask is not None:
        logits = logits.masked_fill(~mask[:, None, :], NEG_INF)
    lse = torch.logsumexp(logits, dim=-1)
    p = _safe_exp(logits, lse.unsqueeze(-1))
    return gqa_apply(p, v), lse


def suffix_attention(q, ks, vs, scale=None):
    """Each sibling attends densely to its OWN suffix: q [n,Hq,D],
    ks/vs [n,Hkv,S,D] -> (out [n,Hq,D], lse [n,Hq])."""
    n, hq, d = q.shape
    hkv = ks.shape[1]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    qg = _acc(q).view(n, hkv, hq // hkv, d)
    logits = torch.einsum("nhgd,nhtd->nhgt", qg, _acc(ks)) * scale
    lse = torch.logsumexp(logits, dim=-1)
    p = _safe_exp(logits, lse.unsqueeze(-1))
    out = torch.einsum("nhgt,nhtd->nhgd", p, _acc(vs))
    return out.reshape(n, hq, d), lse.reshape(n, hq)


def merge_partial(out, lse, blk_out, blk_lse):
    """Exactly combine two attention partials over disjoint key sets.
    Pass out=None for the first block. Empty partials (lse=-inf) are no-ops."""
    if out is None:
        return _acc(blk_out), blk_lse
    new_lse = torch.logaddexp(lse, blk_lse)
    w1 = _safe_exp(lse, new_lse).unsqueeze(-1)
    w2 = _safe_exp(blk_lse, new_lse).unsqueeze(-1)
    return out * w1 + _acc(blk_out) * w2, new_lse


def merge_many(outs, lses):
    """Merge a stack of partials: outs [P,n,Hq,D], lses [P,n,Hq]. Same math the
    distributed reduce-scatter performs (max, rescale, sum, normalise)."""
    m = lses.max(dim=0).values
    w = _safe_exp(lses, m.unsqueeze(0))
    den = w.sum(0)
    out = (_acc(outs) * w.unsqueeze(-1)).sum(0) / den.clamp_min(1e-30).unsqueeze(-1)
    return out, m + torch.log(den)
