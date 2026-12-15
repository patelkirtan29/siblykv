"""Block-sparse attention over the shared prefix, given each sibling's top-k.

SibylKV part 2 (union gather): take the union of all siblings' selected
blocks, load each block ONCE, and let every sibling attend only to its own
selected tokens inside that union (a per-sibling mask). Output is identical
to per-request sparse decoding; only the bytes fetched change.

Both functions return (out [n,Hq,D], lse [n,Hq], stats).
"""
from __future__ import annotations

import torch

from .attention import masked_attention


def block_sets(mask, block_size: int):
    """bool mask [n,L] -> per-sibling selected blocks [n, ceil(L/B)]."""
    n, length = mask.shape
    nb = -(-length // block_size)
    pad = nb * block_size - length
    if pad:
        mask = torch.nn.functional.pad(mask, (0, pad))
    return mask.view(n, nb, block_size).any(-1)


def per_request_sparse(q, k, v, mask, block_size: int = 64):
    """Baseline: every sibling gathers its own blocks and attends separately."""
    outs, lses = [], []
    blocks = block_sets(mask, block_size)
    for i in range(q.shape[0]):
        tok = mask[i].nonzero().squeeze(-1)
        o, l = masked_attention(q[i : i + 1], k[:, tok], v[:, tok])
        outs.append(o)
        lses.append(l)
    stats = dict(blocks_fetched=int(blocks.sum()), union_blocks=int(blocks.any(0).sum()))
    return torch.cat(outs), torch.cat(lses), stats


def union_gather_sparse(q, k, v, mask, block_size: int = 64):
    """SibylKV: fetch the union of selected blocks once, mask per sibling."""
    length = k.shape[1]
    blocks = block_sets(mask, block_size)
    union = blocks.any(0).nonzero().squeeze(-1)
    tok = (union[:, None] * block_size + torch.arange(block_size, device=union.device)).flatten()
    tok = tok[tok < length]
    out, lse = masked_attention(q, k[:, tok], v[:, tok], mask[:, tok])
    stats = dict(blocks_fetched=int(union.numel()), union_blocks=int(union.numel()),
                 per_request_blocks=int(blocks.sum()), tokens_gathered=int(tok.numel()))
    return out, lse, stats
