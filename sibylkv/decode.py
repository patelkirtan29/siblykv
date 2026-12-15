"""One attention decode step for a sibling group (one layer), in every mode
the evaluation compares.

  mode="sibyl"              batched indexer + union gather          (SibylKV, 1 GPU)
  mode="per_request_sparse" per-sibling indexer scan + own gather   (baseline: DSA/Quest-style)
  mode="hydragen"           dense, siblings batched on the prefix   (baseline: Hydragen)
  mode="per_request_dense"  dense, one sibling at a time            (reference)

Prefix attention is merged with each sibling's dense suffix attention via LSE.
ASSUMPTION (not specified in the design doc): sparse selection covers only
the shared prefix; each sibling's own suffix is attended densely.
"""
from __future__ import annotations

import torch

from .attention import masked_attention, merge_partial, suffix_attention
from .indexer import indexer_scores, indexer_scores_per_request, select_topk, selection_mask
from .sparse import per_request_sparse, union_gather_sparse

MODES = ("sibyl", "per_request_sparse", "hydragen", "per_request_dense")


def decode_step(mode, q, k, v, ks=None, vs=None, qi=None, w=None, ki=None, topk=2048,
                block_size=64, scores=None):
    """Returns (out [n,Hq,D] fp32, stats dict).

    For the sparse modes pass indexer inputs (qi, w, ki) or precomputed
    `scores` [n,L] (e.g. oracle scores)."""
    stats = {}
    if mode in ("sibyl", "per_request_sparse"):
        if scores is None:
            scorer = indexer_scores if mode == "sibyl" else indexer_scores_per_request
            scores = scorer(qi, w, ki)
            stats["indexer_scans"] = 1 if mode == "sibyl" else q.shape[0]
        mask = selection_mask(select_topk(scores, topk), k.shape[1])
        fn = union_gather_sparse if mode == "sibyl" else per_request_sparse
        out, lse, s = fn(q, k, v, mask, block_size)
        stats.update(s)
    elif mode == "hydragen":
        out, lse = masked_attention(q, k, v)
    elif mode == "per_request_dense":
        parts = [masked_attention(q[i : i + 1], k, v) for i in range(q.shape[0])]
        out, lse = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    else:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")

    if ks is not None and ks.shape[2] > 0:
        out, lse = merge_partial(out, lse, *suffix_attention(q, ks, vs))
    return out, stats
