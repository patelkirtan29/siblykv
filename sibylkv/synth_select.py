"""Synthetic sibling page selections with a controlled union factor, for model-free crossover benchmarks.

The union factor u = |union of the siblings' pages| / pages per sibling (sibylkv.overlap.union_factor_observed):
1 when every sibling picks the same pages, n when they are disjoint. synth_pages builds n selections of exactly
`budget` pages each whose union is exactly round(u * budget) pages, so the achieved factor is within
0.5 / budget of the request (within 5% for any budget >= 10). Layout: the U = round(u * budget) union pages are
drawn uniformly from the prefix; a core of c of them is held by every sibling (c as large as possible, so the
group looks like "shared core + private tail"); the remaining R = U - c are dealt out as evenly spaced cyclic
windows of budget - c pages, which covers all R exactly.

Bench plumbing shared by scripts/bench_kernels.py and scripts/bench_sharded.py:
  add_synth_args(ap)   --prefix-lens, --page, --budget-frac, --overlap {recorded,low,mid,high}, --union-factor X
  overlap_modes(a)     [(label, union factor or None for "recorded")]
  iter_sources(a)      one Source per recorded setting (--replay) or per --prefix-lens value (synthetic)
  selection(src, ...)  bool [n, num_pages] on CPU: recorded pages, or synthetic ones seeded only by
                       (seed, prefix_len, n, layer, factor), so every rank of a sharded run draws the same selection.

OVERLAP_LEVELS are calibrated on the recorded Qwen2.5-7B-1M selections (results/bench_kernels/a5000_*): shared-
document workloads give u ~ 1.1-1.4, independent questions u ~ 1.4-3.6 (up to 5 at page 16, 32 siblings). A level
above n is clamped to n (fully disjoint).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

OVERLAP_LEVELS = {"low": 3.5, "mid": 2.0, "high": 1.25}
OVERLAP_CHOICES = ("recorded", "low", "mid", "high")


def budget_pages(num_pages: int, frac: float) -> int:
    """Pages per sibling at selection ratio k = frac (at least 1)."""
    return max(1, round(num_pages * frac))


def synth_pages(num_pages: int, siblings: int, budget: int, union_factor: float,
                gen: torch.Generator | None = None) -> list[torch.Tensor]:
    """n sorted, unique LongTensor page ids in [0, num_pages), `budget` each, union of round(u * budget) pages."""
    n, b = siblings, budget
    if n < 1 or b < 1 or b > num_pages:
        raise ValueError(f"need siblings >= 1 and 1 <= budget <= num_pages, got n={n} budget={b} pages={num_pages}")
    U = round(union_factor * b)
    if not (b <= U <= min(n * b, num_pages)):
        raise ValueError(f"union factor {union_factor} -> {U} union pages, feasible range [{b}, {min(n * b, num_pages)}]"
                         f" for n={n}, budget={b}, num_pages={num_pages}")
    union = torch.randperm(num_pages, generator=gen)[:U]          # random order: first c are the core
    c = b if n == 1 else min(b, (n * b - U) // (n - 1))          # largest core that still covers the union
    core, rest = union[:c], union[c:]
    R, w = rest.numel(), b - c                                   # n * w >= R and w <= R by the choice of c
    out = []
    for i in range(n):
        start = (i * R) // n                                     # evenly spaced windows: gaps <= ceil(R/n) <= w
        priv = rest[(start + torch.arange(w)) % R] if w else rest[:0]
        out.append(torch.cat([core, priv]).sort().values)
    return out


def pages_mask(pages: list[torch.Tensor], num_pages: int) -> torch.Tensor:
    """list of page-id tensors -> bool [n, num_pages]."""
    mask = torch.zeros(len(pages), num_pages, dtype=torch.bool)
    for i, p in enumerate(pages):
        mask[i, p] = True
    return mask


def union_factor(mask: torch.Tensor) -> float:
    """|union| / mean pages per sibling of a bool [n, num_pages] selection."""
    return float(mask.any(0).sum()) / max(float(mask.float().sum(1).mean()), 1e-9)


# ---------------------------------------------------------------- bench plumbing
def add_synth_args(ap):
    g = ap.add_argument_group("synthetic selections (used without --replay, or with --overlap other than recorded)")
    g.add_argument("--prefix-lens", type=int, nargs="+", default=[65536],
                   help="prefix lengths (tokens) of the synthetic grid; ignored with --replay")
    g.add_argument("--page", type=int, default=64, help="page size of the synthetic grid; ignored with --replay")
    g.add_argument("--budget-frac", type=float, default=1 / 32,
                   help="pages per sibling = round(frac * num_pages) for synthetic selections (k = 1/32)")
    g.add_argument("--overlap", nargs="+", choices=OVERLAP_CHOICES, default=None,
                   help="recorded (replay as is) and/or synthetic levels low/mid/high = union factor "
                        f"{OVERLAP_LEVELS['low']}/{OVERLAP_LEVELS['mid']}/{OVERLAP_LEVELS['high']} (clamped to n). "
                        "Default: recorded with --replay, else low mid high (unless --union-factor is given)")
    g.add_argument("--union-factor", type=float, nargs="+", default=None,
                   help="explicit synthetic union factors (rows labelled uf<X>), in addition to --overlap")
    return g


def overlap_modes(a) -> list[tuple[str, float | None]]:
    levels = a.overlap
    if levels is None:
        levels = ["recorded"] if a.replay else ([] if a.union_factor else ["low", "mid", "high"])
    if "recorded" in levels and not a.replay:
        raise ValueError("--overlap recorded needs --replay")
    modes = [(lv, None if lv == "recorded" else OVERLAP_LEVELS[lv]) for lv in levels]
    modes += [(f"uf{x:g}", float(x)) for x in (a.union_factor or [])]
    return modes


@dataclass
class Source:
    setting: str
    prefix_len: int
    page: int
    topk: int                       # tokens (recorded topk, or budget * page for synthetic)
    num_pages: int
    budget: int                     # synthetic pages per sibling
    pages: torch.Tensor | None      # recorded bool [steps, layers, n, num_pages] (CPU) or None

    @property
    def max_siblings(self):
        return None if self.pages is None else self.pages.shape[2]


def iter_sources(a):
    if a.replay:
        for path in a.replay:
            rec = torch.load(path, map_location="cpu")
            for setting, r in rec.items():
                P, page = r["prefix_len"], r["page"]
                num_pages = -(-P // page)
                yield Source(setting, P, page, r["topk"], num_pages, budget_pages(num_pages, a.budget_frac),
                             r["pages"])
        return
    for P in a.prefix_lens:
        num_pages = -(-P // a.page)
        b = budget_pages(num_pages, a.budget_frac)
        yield Source(f"synth_P{P}_b{a.page}", P, a.page, b * a.page, num_pages, b, None)


def _seed(*keys):
    s = 0
    for k in keys:
        s = (s * 1_000_003 + int(k)) % (2 ** 62)
    return s


def selection(src: Source, n: int, layer: int, step_index: int, mode, seed: int = 0):
    """-> (bool [n, num_pages] CPU, requested union factor or None), or None if a recording has < n siblings."""
    label, uf = mode
    if uf is None:
        if n > src.max_siblings:
            return None
        return src.pages[step_index, layer, :n].bool().clone(), None
    uf = min(uf, n, src.num_pages / src.budget)
    gen = torch.Generator().manual_seed(_seed(seed, src.prefix_len, n, layer, round(uf * 1000)))
    return pages_mask(synth_pages(src.num_pages, n, src.budget, uf, gen), src.num_pages), uf
