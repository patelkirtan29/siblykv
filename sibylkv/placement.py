"""Per-sibling-group placement: 1 GPU or d GPUs (plan 2026-12-01-efficiency-scheduler.md, task C).

Owner's rule, per group:
  * Default to 1 GPU (no communication, fewest resources). On 1 GPU use BF16 if it fits, else the highest
    precision that fits and is allowed by the group's accuracy table (fp8 before int4_kc).
  * Split only when nothing acceptable fits on 1 GPU, or 1 GPU misses the time-per-token target (tpot_ms)
    and spare GPUs exist. A split is always BF16.
  * Among the options the rule allows, minimise  latency + lam * GPU-time  per decode step
    (J = ms + lam * d * ms). lam = 0 -> fastest; lam = inf -> fewest GPUs (then fastest).

Pool allocator: groups share a fixed pool. Every group is returned: PLACED, QUEUED (fits the pool but not
the GPUs free now) or DOES_NOT_FIT (no option fits even the whole pool). Greedy: admit groups first-come at
their cheapest-in-GPUs option, then hand spare GPUs to the upgrade with the largest benefit per extra GPU;
with <= exhaustive_max groups an exhaustive search over all option combinations replaces it.

Re-check (every RECHECK_INTERVAL decode steps, as the sibling union grows): `recheck` moves a group only if
the predicted saving over the remaining steps exceeds the move cost.

The cost model is anything with predict_ms(prefix_len, siblings, union_pages, precision, d) -> ms per decode
step (sibylkv.cost_model.CostModel, or MeasuredCost below for the oracle). An option whose prediction
raises (e.g. the cost model refuses to extrapolate to an unmeasured d) is skipped and noted in `reason`.
Memory fit is a callable fits(prefix_len, siblings, precision, d) -> bool; see fits_from_measured and
fits_computed.
"""
from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

PRECISION_ORDER = ("bf16", "fp8", "int4_kc")   # 1-GPU preference: highest precision first
D_CHOICES = (1, 2, 4)
RECHECK_INTERVAL = 256
PAGE = 64
TOPK_RATIO = 1 / 32

PLACED, QUEUED, DOES_NOT_FIT = "placed", "queued", "does_not_fit"

GiB = 1024 ** 3
WEIGHTS_GIB = 14.2
# whole model, KV bytes per token; quantized variants keep layers 0, 1, 27 in BF16
KV_BYTES_PER_TOKEN = {"bf16": 57_344, "fp8": 32_544, "int4_kc": 20_944}
# working memory (activations, prefill workspace, allocator slack); calibrated so the bound reproduces the
# measured RTX A5000 fits in results/scheduler/fit_a5000.jsonl (64K fits on 1, 128K needs 2, 256K needs 4)
DEFAULT_RESERVE_GIB = 4.0
PRECISION_ALIASES = {"fp8_token_head": "fp8", "fp8_e4m3": "fp8", "int4": "int4_kc"}

Fits = Callable[[int, int, str, int], bool]


class CostLike(Protocol):
    def predict_ms(self, prefix_len: int, siblings: int, union_pages: float, precision: str, d: int) -> float: ...


@dataclass(frozen=True)
class Group:
    name: str
    prefix_len: int
    siblings: int
    union_pages: float
    accuracy_ok: dict | None = None   # {precision: allowed}; None = no accuracy constraint

    def allowed(self, precision: str) -> bool:
        if self.accuracy_ok is None:
            return True
        return bool(self.accuracy_ok.get(precision, precision == "bf16"))


@dataclass(frozen=True)
class Option:
    d: int
    precision: str
    ms: float
    meets_tpot: bool = True


@dataclass
class Assignment:
    group: Group
    d: int                      # GPUs used; 0 when not placed
    precision: str | None
    pred_ms: float | None       # predicted ms per decode step
    status: str = PLACED
    meets_tpot: bool = True
    reason: str = ""
    moved: bool = False         # set by recheck

    @property
    def gpu_ms(self):
        return None if self.pred_ms is None else self.d * self.pred_ms


# --------------------------------------------------------------------------- objective

def objective(ms: float, d: int, lam: float) -> tuple:
    """Lexicographic key: lam = inf -> (d, ms); else (ms + lam * d * ms, d)."""
    if math.isinf(lam):
        return (float(d), ms)
    return (ms + lam * d * ms, float(d))


def _score(opt: Option, lam: float) -> tuple:
    return (0.0 if opt.meets_tpot else 1.0,) + objective(opt.ms, opt.d, lam)


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


# --------------------------------------------------------------------------- per-group options

def _predict(cost, g: Group, precision, d, union, notes):
    try:
        return float(cost.predict_ms(g.prefix_len, g.siblings, union, precision, d))
    except (ValueError, KeyError, LookupError, NotImplementedError) as e:
        notes.append(f"skipped d={d} {precision}: {e}")
        return None


def one_gpu_precision(g: Group, fits: Fits) -> str | None:
    """BF16 if it fits, else the highest allowed precision that fits on 1 GPU."""
    for p in PRECISION_ORDER:
        if g.allowed(p) and fits(g.prefix_len, g.siblings, p, 1):
            return p
    return None


def group_options(g: Group, cost, fits: Fits, pool_gpus: int, tpot_ms=None, d_choices=D_CHOICES,
                  union=None, notes=None) -> list[Option]:
    """The options the owner's rule allows for one group, cheapest-in-GPUs first.

    1 GPU at the best acceptable precision if that meets the target (or there is no target) -> only that.
    Otherwise BF16 splits that fit; if any of them meets the target, the 1-GPU option is kept as a
    fallback for when the pool has no spare GPUs (flagged meets_tpot=False)."""
    notes = [] if notes is None else notes
    union = g.union_pages if union is None else union
    opts = []
    p1 = one_gpu_precision(g, fits)
    if p1 is not None:
        ms = _predict(cost, g, p1, 1, union, notes)
        if ms is not None:
            o1 = Option(1, p1, ms, tpot_ms is None or ms <= tpot_ms)
            if o1.meets_tpot:
                return [o1]
            opts.append(o1)
    if g.allowed("bf16"):
        for d in sorted(d_choices):
            if d <= 1 or d > pool_gpus or not fits(g.prefix_len, g.siblings, "bf16", d):
                continue
            ms = _predict(cost, g, "bf16", d, union, notes)
            if ms is not None:
                opts.append(Option(d, "bf16", ms, tpot_ms is None or ms <= tpot_ms))
    if not opts and p1 is None and not notes:
        notes.append("nothing acceptable fits on 1 GPU and BF16 fits on no split within the pool")
    return opts


# --------------------------------------------------------------------------- pool allocator

def allocate(groups, option_lists, capacity: int, lam: float, exhaustive_max: int = 6):
    """Choose one option (or queue) per group with sum(d) <= capacity. Returns a list of Option | None."""
    n = len(groups)
    if n and n <= exhaustive_max:
        return _allocate_exhaustive(option_lists, capacity, lam)
    return _allocate_greedy(option_lists, capacity, lam)


def _allocate_greedy(option_lists, capacity, lam):
    choice = [None] * len(option_lists)
    free = capacity
    for i, opts in enumerate(option_lists):            # first come, at the fewest GPUs (then best score)
        if not opts:
            continue
        base = min(opts, key=lambda o: (o.d, _score(o, lam)))
        if base.d <= free:
            choice[i] = base
            free -= base.d
    while free > 0:                                    # spare GPUs: best benefit per extra GPU
        best = None
        for i, opts in enumerate(option_lists):
            cur = choice[i]
            if cur is None:
                continue
            for o in opts:
                extra = o.d - cur.d
                if extra <= 0 or extra > free:
                    continue
                gain = _sub(_score(cur, lam), _score(o, lam))
                if gain <= tuple(0.0 for _ in gain):
                    continue
                per_gpu = tuple(x / extra for x in gain)
                if best is None or per_gpu > best[0]:
                    best = (per_gpu, i, o)
        if best is None:
            break
        _, i, o = best
        free -= o.d - choice[i].d
        choice[i] = o
    return choice


def _allocate_exhaustive(option_lists, capacity, lam):
    best_key, best = None, None
    for combo in itertools.product(*[list(opts) + [None] for opts in option_lists]):
        if sum(o.d for o in combo if o is not None) > capacity:
            continue
        queued = tuple(int(o is None) for o in combo)
        score = (0.0, 0.0, 0.0)
        for o in combo:
            if o is not None:
                score = _add(score, _score(o, lam))
        # fewest queued, then first-come admission, then the objective
        key = (sum(queued), queued, score)
        if best_key is None or key < best_key:
            best_key, best = key, list(combo)
    return best


# --------------------------------------------------------------------------- policies

POLICIES = ("ours", "always_one", "always_split", "length_rule", "oracle")


def _policy_options(policy, g, cost, fits, pool_gpus, tpot_ms, d_choices, notes):
    meets = lambda ms: tpot_ms is None or ms <= tpot_ms  # noqa: E731
    if policy in ("ours", "oracle"):
        return group_options(g, cost, fits, pool_gpus, tpot_ms, d_choices, notes=notes)
    if policy == "always_one":
        p = one_gpu_precision(g, fits)
        if p is None:
            return []
        ms = _predict(cost, g, p, 1, g.union_pages, notes)
        return [] if ms is None else [Option(1, p, ms, meets(ms))]
    if policy == "always_split":
        d = max(x for x in d_choices if x <= pool_gpus)
        cands = [d]
    elif policy == "length_rule":                     # the old size-based rule: BF16, split iff it must
        cands = [x for x in sorted(d_choices) if x <= pool_gpus]
    else:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    for d in cands:
        if g.allowed("bf16") and fits(g.prefix_len, g.siblings, "bf16", d):
            ms = _predict(cost, g, "bf16", d, g.union_pages, notes)
            return [] if ms is None else [Option(d, "bf16", ms, meets(ms))]
    return []


def place(groups: Iterable[Group], pool_gpus: int, cost, fits: Fits, lam: float = 0.0, tpot_ms=None,
          policy: str = "ours", measured=None, d_choices=D_CHOICES, free_gpus: int | None = None,
          exhaustive_max: int = 6) -> list[Assignment]:
    """Place groups on a pool of `pool_gpus` GPUs, of which `free_gpus` (default all) are free now.

    policy: ours | always_one | always_split | length_rule | oracle. oracle runs `ours` on `measured`
    (crossover CSV rows or a path / list of paths) instead of the cost model."""
    groups = list(groups)
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    if policy == "oracle":
        if measured is None:
            raise ValueError("oracle needs measured rows (measured=...)")
        cost = measured if hasattr(measured, "predict_ms") else MeasuredCost(measured)
    capacity = pool_gpus if free_gpus is None else min(free_gpus, pool_gpus)
    notes = [[] for _ in groups]
    option_lists = [_policy_options(policy, g, cost, fits, pool_gpus, tpot_ms, d_choices, notes[i])
                    for i, g in enumerate(groups)]
    choice = allocate(groups, option_lists, capacity, lam, exhaustive_max)
    out = []
    for g, opts, o, nt in zip(groups, option_lists, choice, notes):
        reason = "; ".join(nt)
        if o is not None:
            out.append(Assignment(g, o.d, o.precision, o.ms, PLACED, o.meets_tpot, reason))
        elif opts:
            out.append(Assignment(g, 0, None, None, QUEUED, False, reason or "no free GPUs for it now"))
        else:
            out.append(Assignment(g, 0, None, None, DOES_NOT_FIT, False, reason or "does not fit"))
    return out


# --------------------------------------------------------------------------- re-check

def union_at(g: Group, step: int, growth) -> float:
    """Union pages after `step` decode steps: union0 + growth*step (growth in pages/step), or growth(step)
    when growth is a callable schedule returning union pages. Capped at all prefix pages."""
    u = growth(step) if callable(growth) else g.union_pages + growth * step
    return min(u, math.ceil(g.prefix_len / PAGE))


def recheck(a: Assignment, union_pages: float, remaining_steps: int, cost, fits: Fits, lam: float = 0.0,
            tpot_ms=None, free_gpus: int = 0, move_ms: float = 0.0, d_choices=D_CHOICES) -> Assignment:
    """Re-evaluate a placed group at its current union size. Move it only if the predicted saving over the
    remaining steps exceeds move_ms. The saving is latency x remaining steps when the move restores a missed
    time-per-token target; otherwise it is in objective units, J = ms + lam*d*ms, and with lam = inf a move to
    fewer GPUs is an infinite saving and a move to more GPUs never pays."""
    if a.status != PLACED:
        return a
    g = dataclasses.replace(a.group, union_pages=union_pages)
    notes = []
    cur_ms = _predict(cost, g, a.precision, a.d, union_pages, notes)
    cur_ms = a.pred_ms if cur_ms is None else cur_ms
    cur = Option(a.d, a.precision, cur_ms, tpot_ms is None or cur_ms <= tpot_ms)
    stay = dataclasses.replace(a, group=g, pred_ms=cur_ms, meets_tpot=cur.meets_tpot, moved=False)
    pool = a.d + free_gpus
    opts = [o for o in group_options(g, cost, fits, pool, tpot_ms, d_choices, notes=notes) if o.d <= pool]
    if not opts:
        return stay
    best = min(opts, key=lambda o: _score(o, lam))
    if (best.d, best.precision) == (cur.d, cur.precision):
        return stay
    if not cur.meets_tpot and best.meets_tpot:
        # the move restores the time-per-token target: GPU cost is not traded against a missed target
        saving = (cur.ms - best.ms) * remaining_steps
    elif math.isinf(lam):
        saving = (math.inf if best.d < cur.d else -math.inf if best.d > cur.d
                  else (cur.ms - best.ms) * remaining_steps)
    else:
        saving = (objective(cur.ms, cur.d, lam)[0] - objective(best.ms, best.d, lam)[0]) * remaining_steps
    if saving > move_ms:
        return dataclasses.replace(a, group=g, d=best.d, precision=best.precision, pred_ms=best.ms,
                                   meets_tpot=best.meets_tpot, moved=True,
                                   reason=f"moved {cur.d}->{best.d} GPUs: saving {saving:.1f} > {move_ms} ms")
    return stay


# --------------------------------------------------------------------------- memory fit helpers

def _norm_precision(p: str) -> str:
    return PRECISION_ALIASES.get(p, p)


def _read_rows(src) -> list[dict]:
    if isinstance(src, (str, pathlib.Path)):
        path = pathlib.Path(src)
        if path.suffix == ".csv":
            with open(path, newline="") as f:
                return list(csv.DictReader(f))
        if path.suffix == ".json":
            data = json.loads(path.read_text())
            return data if isinstance(data, list) else data.get("rows", [])
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = list(src)
    if rows and isinstance(rows[0], (str, pathlib.Path)):
        return [r for s in rows for r in _read_rows(s)]
    return rows


def fits_from_measured(src, unknown: bool = False) -> Fits:
    """fits() from measured rows (results/scheduler/fit_<gpu>.jsonl: prefix_len, siblings, precision, gpus,
    fits[, prefill]). For quantized precisions rows with prefill == "quant" win over prefill == "bf16" (BF16
    prefill OOMs before the quantized store exists). Unmeasured points use monotonicity: a failure at <= L,
    <= n, >= d means does not fit; a fit at >= L, >= n, <= d means fits; otherwise `unknown`."""
    table: dict = {}
    rank: dict = {}
    for r in _read_rows(src):
        p = _norm_precision(str(r["precision"]))
        key = (int(r["prefix_len"]), int(r["siblings"]), p, int(r.get("gpus", r.get("world", 1))))
        pre = r.get("prefill")
        rk = 2 if (p != "bf16" and pre == "quant") or (p == "bf16" and pre in (None, "bf16")) else \
            1 if pre is None else 0
        ok = r["fits"] if isinstance(r["fits"], bool) else str(r["fits"]).lower() == "true"
        if key not in rank or rk > rank[key]:
            table[key], rank[key] = ok, rk

    def fits(prefix_len, siblings, precision, d):
        p = _norm_precision(precision)
        key = (prefix_len, siblings, p, d)
        if key in table:
            return table[key]
        for (L, n, q, dd), ok in table.items():
            if q == p and not ok and L <= prefix_len and n <= siblings and dd >= d:
                return False
        for (L, n, q, dd), ok in table.items():
            if q == p and ok and L >= prefix_len and n >= siblings and dd <= d:
                return True
        return unknown

    return fits


def fits_computed(gpu_mem_gib: float, weights_gib: float = WEIGHTS_GIB, reserve_gib: float = DEFAULT_RESERVE_GIB,
                  kv_bytes_per_token: dict | None = None, suffix_tokens: int = 0,
                  shard_weights: bool = False) -> Fits:
    """Computed bound: weights + KV(prefix, precision)/d + sibling suffix KV/d (BF16) + reserve <= GPU memory.

    Weights are replicated on every GPU unless shard_weights. Use for GPUs without measured rows
    (e.g. H100 80 GB, where BF16 256K fits on 1 GPU)."""
    kv = dict(KV_BYTES_PER_TOKEN if kv_bytes_per_token is None else kv_bytes_per_token)

    def fits(prefix_len, siblings, precision, d):
        p = _norm_precision(precision)
        kv_gib = (prefix_len * kv[p] + siblings * suffix_tokens * kv["bf16"]) / GiB / d
        w = weights_gib / d if shard_weights else weights_gib
        return w + kv_gib + reserve_gib <= gpu_mem_gib

    return fits


class PrecisionAliases:
    """Wrap a cost model whose precisions use bench names (e.g. fit on kv_dtype 'fp8_token_head') so that
    predict_ms(..., 'fp8', ...) works: tries the placement name first, then each bench alias."""

    def __init__(self, cost):
        self.cost = cost

    def _call(self, fn, prefix_len, siblings, union_pages, precision, d):
        names = precision_names(precision)
        err = None
        for name in names:
            try:
                return fn(prefix_len, siblings, union_pages, name, d)
            except KeyError as e:   # unknown precision; other errors (e.g. extrapolation) propagate
                err = e
        raise err

    def predict_ms(self, *args):
        return self._call(self.cost.predict_ms, *args)

    def __getattr__(self, name):
        if name == "cost":
            raise AttributeError(name)
        return getattr(self.cost, name)


# --------------------------------------------------------------------------- measured cost (oracle)

def precision_names(p: str) -> list[str]:
    """The placement name first, then the bench kv_dtype names that alias to it (fp8 -> fp8_token_head)."""
    return [p] + [k for k, v in PRECISION_ALIASES.items() if v == p]


FIT_FILTERS = dict(page=64, graphs="yes", select="pages", collective="allgather")  # fit_cost_model defaults


class MeasuredCost:
    """predict_ms from measured bench / crossover rows, in the same units as CostModel.predict_ms: one WHOLE
    decode step (all layers, selection + attention + communication).

    Rows go through sibylkv.cost_model.filter_rows (normalize_rows: its total_ms is the full per-layer step,
    also for bench_sharded rows whose raw total_ms excludes selection) with the fit's filters. Rows of one cell
    (prefix_len, siblings, kv_dtype, d, overlap) are the timed layers (0/13/27): the step is num_layers x the
    mean per-layer total_ms at the mean per-layer union. A query takes the nearest measured prefix_len within
    `len_tol` (benches report e.g. 260043 for 256K), then the nearest union; an unmeasured cell raises KeyError."""

    def __init__(self, rows, method: str | None = None, gpu: str | None = None, num_layers: int = 28,
                 len_tol: float = 0.05, filters: dict | None = None):
        from . import cost_model as CM   # lazy: placement does not need task B to import
        f = dict(FIT_FILTERS, **(filters or {}))
        norm = CM.filter_rows(_read_rows(rows), gpu=gpu, method=method, **f)
        groups: dict = {}
        for r in norm:
            key = (int(r["prefix_len"]), int(r["siblings"]), str(r["kv_dtype"]), int(r["world"]), r["overlap"])
            groups.setdefault(key, []).append(r)
        self.num_layers, self.len_tol = num_layers, len_tol
        self.cells: dict = {}
        for (L, n, p, d, _), rs in groups.items():
            k = len(rs)
            self.cells.setdefault((n, p, d), []).append(
                (L, sum(float(r["union_pages"]) for r in rs) / k,
                 num_layers * sum(float(r["total_ms"]) for r in rs) / k,
                 num_layers * sum(float(r["comm_ms"] or 0.0) for r in rs) / k))

    def _row(self, prefix_len, siblings, union_pages, precision, d):
        for name in precision_names(precision):
            cands = self.cells.get((int(siblings), name, int(d)), [])
            if not cands:
                continue
            L = min({c[0] for c in cands}, key=lambda x: abs(x - prefix_len))
            if abs(L - prefix_len) > self.len_tol * prefix_len:
                continue
            return min((c for c in cands if c[0] == L), key=lambda c: (abs(c[1] - union_pages), c[1]))
        raise KeyError(f"no measured row for L={prefix_len} n={siblings} {precision} d={d}")

    def predict_ms(self, prefix_len, siblings, union_pages, precision, d):
        return self._row(prefix_len, siblings, union_pages, precision, d)[2]

    def comm_ms(self, prefix_len, siblings, union_pages, precision, d):
        return self._row(prefix_len, siblings, union_pages, precision, d)[3]
