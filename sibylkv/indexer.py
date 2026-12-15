"""Sparse indexer: scores every prefix token for every sibling, then top-k.

SibylKV part 1 (batched indexer): the shared prefix's indexer keys are scanned
ONCE for all siblings in one batched pass, instead of once per sibling. Each
sibling still gets exactly its own top-k.

Two scorers:
  * LightningIndexer / indexer_scores: DSA-style indexer
        I[n, s] = sum_j w[n, j] * ReLU(qI[n, j] . kI[s])
    The plan is to train one on a frozen Llama-3.1-8B (not done yet; the
    module here is randomly initialised and only defines shapes/compute).
  * oracle_scores: true attention probabilities of the model, summed over
    heads. Needs no training; used for the week-1 overlap measurement as a
    stand-in until the trained indexer exists.
"""
from __future__ import annotations

import torch
from torch import nn

from .attention import gqa_logits


class LightningIndexer(nn.Module):
    """DSA-style lightweight indexer (untrained placeholder)."""

    def __init__(self, hidden: int, n_heads: int = 16, head_dim: int = 64):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.wq = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden, head_dim, bias=False)
        self.ww = nn.Linear(hidden, n_heads, bias=False)

    def keys(self, h):  # h [L, hidden] -> indexer keys [L, Di]  (cached once per prefix)
        return self.wk(h)

    def queries(self, h):  # h [n, hidden] -> (qI [n, Hi, Di], w [n, Hi])
        return self.wq(h).view(-1, self.n_heads, self.head_dim), self.ww(h)


def indexer_scores(qi, w, ki):
    """Batched: ONE scan of the prefix keys ki [L,Di] for all n siblings.
    qi [n,Hi,Di], w [n,Hi] -> scores [n,L]."""
    s = torch.relu(torch.einsum("nhd,ld->nhl", qi, ki))
    return torch.einsum("nh,nhl->nl", w, s)


def indexer_scores_per_request(qi, w, ki):
    """Baseline: each sibling scans the prefix on its own (n scans)."""
    return torch.cat([indexer_scores(qi[i : i + 1], w[i : i + 1], ki) for i in range(qi.shape[0])])


def oracle_scores(q, k):
    """Oracle indexer from the model's own attention: q [n,Hq,D], prefix
    keys k [Hkv,L,D] -> [n,L] = sum over heads of softmax probabilities."""
    return torch.softmax(gqa_logits(q, k), dim=-1).sum(1)


def select_topk(scores, k: int):
    """scores [n,L] -> sorted token indices [n,k'] with k' = min(k, L)."""
    idx = scores.topk(min(k, scores.shape[-1]), dim=-1).indices
    return idx.sort(dim=-1).values


def selection_mask(idx, length: int):
    """token indices [n,k] -> bool mask [n,length]."""
    m = torch.zeros(idx.shape[0], length, dtype=torch.bool, device=idx.device)
    return m.scatter_(1, idx, True)
