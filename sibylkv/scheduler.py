"""SibylKV part 4: overlap-aware scheduler.

For each sibling group it picks the shard count d and the KV precision:
  1. memory sets the minimum d for each precision,
  2. the accuracy budget rules out precisions,
  3. a cost model decides between quantizing to fit and splitting to fit.
It re-checks every ~256 tokens and moves KV only when the savings outweigh
the cost of the move.

The hardware/indexer constants on the presets are PLACEHOLDERS; the fitted
terms on ClusterSpec (select_*, attn_fixed_s, fetch_bw, merge_fixed_s) come
from measured kernel/sharding CSVs via sibylkv.scheduler_fit and default to
values that leave the placeholder model unchanged. Default objective is GPU-time per decode step (latency x d),
since a serving cluster runs a mix of groups.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from .quant import BYTES_PER_ELEM, PRECISIONS

RECHECK_INTERVAL = 256


class DoesNotFit(RuntimeError):
    """No (shards, precision) option fits memory and the accuracy budget."""


def load_accuracy_table(path) -> dict:
    """Read {precision: {"needle_drop": points, "kl": ..., ...}} into GroupFeatures.accuracy_drop.

    Keys starting with "_" are metadata and skipped; precisions absent from the file stay
    unmeasured, which the scheduler treats as not allowed."""
    with open(path) as f:
        raw = json.load(f)
    table = {}
    for p, v in raw.items():
        if p.startswith("_"):
            continue
        if p not in PRECISIONS:
            raise ValueError(f"unknown precision {p!r} in {path}; expected one of {PRECISIONS}")
        if not isinstance(v, dict) or "needle_drop" not in v:
            raise ValueError(f"{path}: entry {p!r} needs a 'needle_drop' (points)")
        table[p] = float(v["needle_drop"])
    return table


@dataclass
class ModelSpec:
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    weight_bytes: float
    indexer_key_bytes_per_token: float = 64 * 2  # per layer: Di=64 in bf16 (placeholder)

    def kv_bytes_per_token(self, precision="bf16"):
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * BYTES_PER_ELEM[precision]


LLAMA_31_8B = ModelSpec(num_layers=32, num_q_heads=32, num_kv_heads=8, head_dim=128, weight_bytes=16.06e9)
# the model the A5000 kernel benchmarks were run with (bench_kernels.py / bench_sharded.py defaults)
QWEN25_7B_1M = ModelSpec(num_layers=28, num_q_heads=28, num_kv_heads=4, head_dim=128, weight_bytes=15.2e9)


@dataclass
class ClusterSpec:
    num_gpus: int = 4
    gpu_mem_bytes: float = 80e9
    mem_reserve: float = 0.10       # activations, workspace, fragmentation
    hbm_bw: float = 3.0e12           # bytes/s achievable (placeholder)
    link_bw: float = 300e9           # NVLink-class (placeholder)
    link_latency_s: float = 10e-6
    shard_options: tuple = (1, 2, 4, 8)
    # fitted terms (sibylkv.scheduler_fit); the defaults reproduce the placeholder model exactly
    select_fixed_s: float = 0.0        # per layer: indexer/top-k launch + fixed work
    select_per_sibling_s: float = 0.0  # per layer per sibling
    attn_fixed_s: float = 0.0          # per layer: union-gather attention fixed cost
    fetch_bw: float | None = None      # bytes/s for the KV fetch; None -> hbm_bw
    merge_fixed_s: float | None = None # per layer per merge (d > 1); None -> link terms only


# 2x RTX A5000 (24 GB) as on the class queue. Bandwidths are placeholders until fitted:
# ~85% of 768 GB/s HBM peak, PCIe 4.0 x16 between the two cards.
A5000_X2 = ClusterSpec(num_gpus=2, gpu_mem_bytes=24e9, hbm_bw=650e9, link_bw=25e9,
                       link_latency_s=20e-6, shard_options=(1, 2))
# 4x RTX A5000: measured, 256K BF16 on Qwen2.5-7B-1M needed all 4 (2 ran out of memory).
A5000_X4 = ClusterSpec(num_gpus=4, gpu_mem_bytes=24e9, hbm_bw=650e9, link_bw=25e9,
                       link_latency_s=20e-6, shard_options=(1, 2, 4))


@dataclass
class GroupFeatures:
    n_siblings: int
    prefix_len: int
    topk: int = 2048
    overlap: float = 0.7                       # estimated sibling top-k overlap
    # measured accuracy drop per precision; precisions not listed are treated
    # as unmeasured and therefore NOT allowed
    accuracy_drop: dict = field(default_factory=lambda: {"bf16": 0.0})
    accuracy_budget: float = 1.0               # max allowed accuracy drop (points)
    # page size of page-level selection: shards then exchange per-sibling PAGE candidates (score fp32 + index int32
    # = 8 bytes per page) instead of token candidates (12 bytes per token); None keeps the token model
    page: int | None = None


@dataclass
class Decision:
    shards: int
    precision: str
    est_step_s: float = math.nan
    reason: str = ""


def union_factor(n: int, overlap: float) -> float:
    """Blocks the group needs, in units of one sibling's blocks: 1 + (n-1)(1-o)."""
    return 1 + (n - 1) * (1 - overlap)


def min_shards(g: GroupFeatures, m: ModelSpec, c: ClusterSpec, precision: str):
    usable = c.gpu_mem_bytes * (1 - c.mem_reserve) - m.weight_bytes
    if usable <= 0:
        return None
    kv = g.prefix_len * m.kv_bytes_per_token(precision)
    need = math.ceil(kv / usable)
    for d in c.shard_options:
        if d >= need and d <= c.num_gpus:
            return d
    return None


def step_cost(g: GroupFeatures, m: ModelSpec, c: ClusterSpec, d: int, precision: str) -> float:
    """Estimated latency of one decode step (all layers), attention side only.

    scan + fetch + merge, plus the fitted per-layer fixed costs
    num_layers * (select_fixed + select_per_sibling * n + attn_fixed) when set."""
    scan = (g.prefix_len / d) * m.indexer_key_bytes_per_token * m.num_layers / c.hbm_bw
    fetched_tokens = min(g.prefix_len, union_factor(g.n_siblings, g.overlap) * g.topk)
    fetch_bw = c.hbm_bw if c.fetch_bw is None else c.fetch_bw
    fetch = (fetched_tokens / d) * m.kv_bytes_per_token(precision) / fetch_bw
    merge = 0.0
    if d > 1:
        cand = (g.n_siblings * math.ceil(g.topk / g.page) * 8) if g.page else g.n_siblings * g.topk * 12
        partial = g.n_siblings * m.num_q_heads * (m.head_dim + 1) * 4
        merge = m.num_layers * (2 * c.link_latency_s + (cand + partial) * (d - 1) / d / c.link_bw)
        if c.merge_fixed_s is not None:
            merge += m.num_layers * c.merge_fixed_s
    fixed = c.select_fixed_s + c.select_per_sibling_s * g.n_siblings + c.attn_fixed_s
    return scan + fetch + merge + m.num_layers * fixed   # + 0.0 with the defaults: unchanged


class Scheduler:
    def __init__(self, model: ModelSpec = LLAMA_31_8B, cluster: ClusterSpec | None = None,
                 objective: str = "gpu_time"):
        self.m, self.c = model, cluster or ClusterSpec()
        assert objective in ("gpu_time", "latency")
        self.objective = objective

    def candidates(self, g: GroupFeatures):
        out = []
        for p in PRECISIONS:
            if g.accuracy_drop.get(p, math.inf) > g.accuracy_budget:
                continue  # accuracy budget rules this precision out
            d0 = min_shards(g, self.m, self.c, p)
            if d0 is None:
                continue
            for d in self.c.shard_options:
                if d0 <= d <= self.c.num_gpus:
                    out.append((d, p, step_cost(g, self.m, self.c, d, p)))
        return out

    def score(self, d, cost):
        return cost * d if self.objective == "gpu_time" else cost

    def decide(self, g: GroupFeatures) -> Decision:
        cands = self.candidates(g)
        if not cands:
            raise DoesNotFit("does not fit: no (shards, precision) fits memory and the accuracy budget")
        d, p, cost = min(cands, key=lambda t: (self.score(t[0], t[2]), t[0], PRECISIONS.index(t[1])))
        return Decision(d, p, cost, f"{len(cands)} feasible options; min {self.objective}")

    def should_move(self, g: GroupFeatures, current: Decision, proposed: Decision,
                    remaining_tokens: int) -> bool:
        """Re-plan only if the saving over the remaining tokens beats moving the KV."""
        if (current.shards, current.precision) == (proposed.shards, proposed.precision):
            return False
        cur = self.score(current.shards, step_cost(g, self.m, self.c, current.shards, current.precision))
        new = self.score(proposed.shards, step_cost(g, self.m, self.c, proposed.shards, proposed.precision))
        moved = g.prefix_len * self.m.kv_bytes_per_token(proposed.precision)
        move_s = moved / self.c.link_bw
        return (cur - new) * remaining_tokens > move_s


# ---- baseline policies from the evaluation plan -------------------------------

class AlwaysOneGPU(Scheduler):
    def decide(self, g):
        for p in PRECISIONS:  # bf16 if it fits, else quantize
            if g.accuracy_drop.get(p, math.inf) <= g.accuracy_budget and min_shards(g, self.m, self.c, p) == 1:
                return Decision(1, p, step_cost(g, self.m, self.c, 1, p), "always 1 GPU")
        raise DoesNotFit("does not fit on one GPU within the accuracy budget")


class AlwaysSplit(Scheduler):
    def decide(self, g):
        d = self.c.num_gpus
        d0 = min_shards(g, self.m, self.c, "bf16")
        if d0 is None or d0 > d:
            raise DoesNotFit(f"does not fit: bf16 KV needs more than {d} GPUs")
        return Decision(d, "bf16", step_cost(g, self.m, self.c, d, "bf16"), "always split")


class UniformQuant(Scheduler):
    def __init__(self, precision="fp8", **kw):
        super().__init__(**kw)
        self.precision = precision

    def decide(self, g):
        d = min_shards(g, self.m, self.c, self.precision)
        if d is None:
            raise DoesNotFit(f"does not fit: {self.precision} KV needs more than {self.c.num_gpus} GPUs")
        return Decision(d, self.precision, step_cost(g, self.m, self.c, d, self.precision), "uniform quant")
