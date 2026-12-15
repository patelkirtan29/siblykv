"""Paged layout of the shared prefix KV, as serving engines (vLLM, FlashInfer) store it.

Dense prefix K/V [Hkv, P, D] become pages [num_pages, page, Hkv, D] ("NHD"); the last page is
zero-padded past P. Page selections are bool [n, num_pages] (sibling x page).

union_plan turns a selection into the (pages to visit, per-sibling hits) pair that
kernels.union_decode.union_decode consumes. It is split out so a caller can build it outside a timed or
CUDA-graph-captured region; compact=False gives a plan whose shapes do not depend on the selection (every
page is listed, unselected ones are skipped by the kernel), so it can be built inside a CUDA graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PagedPrefix:
    k: torch.Tensor      # [num_pages, page, Hkv, D]
    v: torch.Tensor      # [num_pages, page, Hkv, D]
    page: int
    length: int          # P: real tokens; positions >= P in the last page are padding

    @property
    def num_pages(self) -> int:
        return self.k.shape[0]

    @classmethod
    def from_dense(cls, K: torch.Tensor, V: torch.Tensor, page: int) -> "PagedPrefix":
        hkv, p, d = K.shape
        n = -(-p // page)
        pad = n * page - p

        def paged(x):
            return nn.functional.pad(x, (0, 0, 0, pad)).view(hkv, n, page, d).permute(1, 2, 0, 3).contiguous()

        return cls(paged(K), paged(V), page, p)

    def to_dense(self):
        def dense(x):
            n, page, hkv, d = x.shape
            return x.permute(2, 0, 1, 3).reshape(hkv, n * page, d)[:, : self.length]

        return dense(self.k), dense(self.v)


def pages_from_tokens(tok_mask: torch.Tensor, page: int) -> torch.Tensor:
    """bool [n, P] selected tokens -> bool [n, num_pages] pages that hold at least one."""
    n, p = tok_mask.shape
    pages = -(-p // page)
    return nn.functional.pad(tok_mask, (0, pages * page - p)).view(n, pages, page).any(-1)


def union_plan(sel: torch.Tensor, attend: str = "own", compact: bool = True):
    """bool [n, num_pages] -> (union int32 [u], hits int8 [n, u]) for union_decode.

    compact=True: union = pages some sibling selected (nonzero: a host sync, data-dependent size).
    compact=False: union = every page (fixed size, no sync); a page nobody selected has an all-zero hits column.
    hits[i, j] = sibling i attends page union[j]: its own selection (attend="own") or any union page ("union")."""
    if attend not in ("own", "union"):
        raise ValueError(f"attend must be 'own' or 'union', got {attend!r}")
    n, num_pages = sel.shape
    if compact:
        union = sel.any(0).nonzero().flatten().to(torch.int32)
        hits = sel[:, union.long()] if attend == "own" else torch.ones(n, union.numel(), dtype=torch.bool,
                                                                         device=sel.device)
    else:
        union = torch.arange(num_pages, dtype=torch.int32, device=sel.device)
        hits = sel if attend == "own" else sel.any(0, keepdim=True).expand(n, num_pages)
    return union, hits.to(torch.int8).contiguous()
