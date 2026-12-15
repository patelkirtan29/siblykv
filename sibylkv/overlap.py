"""Contribution 1 (measurement): how much do siblings' top-k selections overlap?

All functions take a bool selection mask [n, L] (tokens) or block mask.
"""
from __future__ import annotations

import torch


def pairwise_jaccard(mask):
    """Mean Jaccard |A∩B| / |A∪B| over all sibling pairs."""
    m = mask.float()
    inter = m @ m.T
    sizes = m.sum(1)
    union = sizes[:, None] + sizes[None, :] - inter
    n = m.shape[0]
    iu = torch.triu_indices(n, n, 1)
    return float((inter / union.clamp_min(1))[iu[0], iu[1]].mean()) if n > 1 else 1.0


def mean_pairwise_overlap(mask):
    """Mean |A∩B| / |A| over ordered pairs (fraction of my picks you also picked)."""
    m = mask.float()
    inter = m @ m.T
    frac = inter / m.sum(1, keepdim=True).clamp_min(1)
    n = m.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=m.device)
    return float(frac[off].mean()) if n > 1 else 1.0


def union_factor_observed(mask):
    """|union| / mean |A_i|: the group's fetch cost in units of one sibling's."""
    return float(mask.any(0).sum() / mask.float().sum(1).mean().clamp_min(1))


def implied_overlap(mask):
    """Solve union_factor = 1 + (n-1)(1-o) for o (the design doc's model)."""
    n = mask.shape[0]
    if n < 2:
        return 1.0
    return 1 - (union_factor_observed(mask) - 1) / (n - 1)
