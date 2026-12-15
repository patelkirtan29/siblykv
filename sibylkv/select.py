"""Page-level top-k selection: indexer scores [n, P] -> selected pages bool [n, num_pages] directly.

The token path (scripts/bench_kernels.py before --select pages) is
    scores.topk(k) -> scatter into a bool [n, P] token mask -> paged.pages_from_tokens,
three launches and two [n, P] passes after the scan. A page holds one of a sibling's top-k tokens iff its
best token does, i.e. iff page_max >= the k-th largest token score. So with no ties at that threshold,

    pages holding the top-k tokens == the top-m pages by page_max,  m = how many pages the top-k tokens touch.

This module works on page_max = scores.view(n, num_pages, page).amax(-1) (padding past P is -inf), so the
remaining top-k runs over num_pages (P / page) entries instead of P, and no token mask is built:

  page_max(scores, page)                  [n, P] -> [n, num_pages] best token score per page
  topk_pages(page_scores, budget)         top-m pages per sibling, m an int or a per-sibling LongTensor [n]
  pages_for_topk_tokens(scores, page, k)  exact replacement for the token path (threshold on page_max)
  pages_from_token_topk(scores, page, k)  the token path itself, as the reference

sibylkv.kernels.indexer.batched_index_page_scores fuses the indexer scan with page_max on the GPU, so the
per-token scores are never written. All functions here are plain PyTorch and run on CPU.
"""
from __future__ import annotations

import torch
from torch import nn

from sibylkv.paged import pages_from_tokens


def page_max(scores: torch.Tensor, page: int) -> torch.Tensor:
    """scores [n, P] -> [n, ceil(P / page)], each page's max token score (positions past P are ignored)."""
    n, p = scores.shape
    pages = -(-p // page)
    pad = pages * page - p
    if pad:
        scores = nn.functional.pad(scores, (0, pad), value=float("-inf"))
    return scores.view(n, pages, page).amax(-1)


def topk_pages(page_scores: torch.Tensor, budget, max_budget: int | None = None) -> torch.Tensor:
    """page_scores [n, num_pages] -> bool [n, num_pages]: each sibling's `budget` best pages.

    budget is an int (same for every sibling) or an integer tensor [n] (per sibling). For a tensor, the top-k
    runs once at k = max_budget (default int(budget.max()), a host sync; pass it to stay CUDA-graph safe) and
    each sibling keeps its first budget[i] pages."""
    n, num_pages = page_scores.shape
    out = torch.zeros(n, num_pages, dtype=torch.bool, device=page_scores.device)
    if isinstance(budget, int):
        k = min(budget, num_pages)
        return out.scatter_(1, page_scores.topk(k, 1).indices, True) if k > 0 else out
    k = min(int(budget.max()) if max_budget is None else max_budget, num_pages)
    if k <= 0:
        return out
    idx = page_scores.topk(k, 1).indices
    keep = torch.arange(k, device=page_scores.device)[None, :] < budget.to(page_scores.device)[:, None]
    return out.scatter_(1, idx, keep)


def pages_for_topk_tokens(scores: torch.Tensor, page: int, topk: int) -> torch.Tensor:
    """Same pages as pages_from_token_topk (when the k-th score is not tied), without the token mask: a page is
    selected iff its max score reaches the sibling's k-th largest token score."""
    thr = scores.topk(topk, 1).values[:, -1:]
    return page_max(scores, page) >= thr


def pages_from_token_topk(scores: torch.Tensor, page: int, topk: int) -> torch.Tensor:
    """Reference token path: top-k tokens -> token mask -> pages holding at least one."""
    tok = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores.topk(topk, 1).indices, True)
    return pages_from_tokens(tok, page)
