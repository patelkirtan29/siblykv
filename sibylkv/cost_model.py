"""Measured cost model T(L, n, union, precision, d) for the 1-GPU vs split placement decision.

One decode step of a sibling group (n siblings sharing a prefix of L tokens), per layer, in ms:

  T(d) = s0 + s1 * L/d + s2 * n*L/d                          selection: indexer scan of the rank's L/d tokens
                                                              (one batched scan; the per-sibling top-k part
                                                              grows with n*L/d)
       + a0 + a1 * U + a2 * n*U                               attention over the rank's union pages U
       + [d>1] * (c0_d + cn_d * n)                            communication, PER WORLD SIZE d: (out, lse)
                                                              partials all-gather + merge, selection-score
                                                              exchange, rank skew. The payload grows with n (and
                                                              with d for an all-gather), and on A5000 x4 (PCIe)
                                                              the d=4 cost grows ~4x faster with n than d=2's, so
                                                              one shared c0 + c1*log2(d) + c2*payload cannot hold
                                                              both (it got 25% held-out crossover agreement on
                                                              the FlashInfer 1/2/4-GPU data; per-d terms: ~88%)
  U    = union_pages * rho_d / d                              rho_d = measured load imbalance of a contiguous
                                                              page split (median max shard union * d / union, per
                                                              d; 1 at d=1)

Parameters are fitted per (gpu, method, kv precision) by non-negative least squares on relative error (so the
fit minimises ~MAPE and every term stays physical), jointly over all world sizes: d=1 rows pin the selection and
attention terms (s0 and a0 are one intercept, "fixed": a constant cannot be split between them), the rows of each
d>1 add that d's two communication terms (names comm_fixed@d<d>, comm_n@d<d>). predict_ms() returns the WHOLE step, all layers: num_layers * per-layer T. The benches time
single layers (0, 13, 27) and the per-layer union differs by layer, so union_pages passed to predict_ms is the
MEAN per-layer union (64-token pages); T is linear in U, so num_layers * T(mean U) = sum over layers.

predict_ms refuses (ExtrapolationError) a d that has no fitted rows for that precision (e.g. d=4 when only d in
{1, 2} was measured, or any d>1 when no communication row was fitted) unless allow_extrapolate=True; an
extrapolated d borrows the communication terms and rho of the largest fitted d (none -> 0 and 1) and warns.

Input rows (normalize_rows) accept three layouts and map them to one schema:
  crossover CSV (task A)   gpu, world, prefix_len, siblings, kv_dtype, method, overlap_mode, union_pages,
                           union_factor, select_ms, attn_ms, comm_ms, total_ms, graphs  (full step = step_ms
                           if the row has it, else total_ms)
  bench_kernels.py (d=1)   total_ms = select_ms + attn_ms; no world (1), kv_dtype (bf16), overlap_mode
                           (recorded: the replayed real selections, keyed by `setting`)
  bench_sharded.py (d>1)   its total_ms is ATTENTION ONLY (local + comm + merge, max over ranks), so the full step
                           = step_ms if present (task A: max over ranks of select + select_comm + total), else
                           (unsharded_select_ms + unsharded_ms) / e2e_speedup (= max over ranks of select +
                           select_comm + total), else select_ms + select_comm_ms + total_ms; attn_ms = local_ms_max,
                           comm_ms = full - select_ms - attn_ms (communication incl. waiting for the slower rank).
                           Rows without selection timing (--select none) are skipped: they are not a full step.
                           No method column -> "sibyl" (the bench's default before --method existed). Each
                           allgather row also yields the paired d=1 row (unsharded_select_ms + unsharded_ms, same
                           method, storage and graphs mode, on rank 0).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import re
import statistics
import warnings
from dataclasses import dataclass, field

import numpy as np

from .scheduler import QWEN25_7B_1M, ModelSpec

PLAN_METHOD = "sibyl_fi_union"
FEATURES = ("fixed", "sel_scan", "sel_scan_n", "attn_union", "attn_union_n")   # shared; + per-d comm terms
# human units for describe(): (scale, unit) applied to the coefficient
UNITS = {"fixed": (1, "ms (s0 + a0: selection + attention launch/fixed work)"), "sel_scan": (1e6, "ms per 1M tokens/rank"),
         "sel_scan_n": (1e6, "ms per 1M sibling-tokens/rank"),
         "attn_union": (1e3, "ms per 1000 pages/rank"), "attn_union_n": (1e3, "ms per 1000 sibling-pages/rank"),
         "comm_fixed": (1, "ms"), "comm_n": (1, "ms per sibling")}


def comm_names(d) -> tuple:
    return f"comm_fixed@d{d}", f"comm_n@d{d}"


def feature_names(split_worlds) -> list:
    return list(FEATURES) + [c for d in split_worlds for c in comm_names(d)]


class ExtrapolationError(ValueError):
    """predict_ms asked for a world size with no fitted rows (no communication measured for it)."""


# ------------------------------------------------------------------------------------------------ rows

def norm_gpu(name) -> str:
    """'NVIDIA RTX A5000' / 'NVIDIA_RTX_A5000' -> 'rtx_a5000'; 'NVIDIA H100 80GB HBM3' -> 'h100_80gb_hbm3'."""
    s = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return re.sub(r"^nvidia_", "", s)


def gpu_matches(gpu: str, query) -> bool:
    return query is None or norm_gpu(query) in gpu


def _has(r, k):
    v = r.get(k)
    return v is not None and v != "" and not (isinstance(v, float) and math.isnan(v))


def _f(r, k, default=None):
    return float(r[k]) if _has(r, k) else default


def _shard_max(r):
    if not _has(r, "union_pages_per_shard"):
        return None
    return max(int(float(x)) for x in str(r["union_pages_per_shard"]).split("/"))


def normalize_rows(raw) -> list[dict]:
    """Map crossover / bench_kernels / bench_sharded rows to one schema (see module docstring). Idempotent."""
    out, skipped = [], 0
    for r in raw:
        if r.get("_norm"):
            out.append(r)
            continue
        n = int(float(r["siblings"]))
        union = float(r["union_pages"])
        world = int(float(r["world"])) if _has(r, "world") else 1
        setting = r.get("setting") or ""
        mode = r.get("overlap_mode") or "recorded"
        if _has(r, "union_factor"):
            uf = float(r["union_factor"])
        elif _has(r, "pages_per_sibling"):
            uf = union / float(r["pages_per_sibling"])
        elif _has(r, "selected_pages_per_shard"):
            uf = union / (sum(float(x) for x in str(r["selected_pages_per_shard"]).split("/")) / n)
        else:
            uf = None
        base = dict(_norm=True, gpu=norm_gpu(r["gpu"]), gpu_raw=r["gpu"], world=world,
                    method=r.get("method") or "sibyl", kv_dtype=r.get("kv_dtype") or "bf16",
                    prefix_len=int(float(r["prefix_len"])), siblings=n, union_pages=union, union_factor=uf,
                    overlap_mode=mode, overlap=(f"recorded:{setting}" if mode == "recorded" and setting else mode),
                    setting=setting, page=int(float(r["page"])) if _has(r, "page") else None,
                    layer=r.get("layer"), graphs=r.get("graphs") or "no", select=r.get("select") or None,
                    collective=r.get("collective") or None, shard_union_max=None, source="kernels")
        if _has(r, "collective") and world > 1:                       # bench_sharded layout
            sel = _f(r, "select_ms")
            if sel is None:
                skipped += 1
                continue
            if _has(r, "step_ms"):                                    # task A crossover column
                full = float(r["step_ms"])
            elif all(_has(r, k) for k in ("e2e_speedup", "unsharded_ms", "unsharded_select_ms")) \
                    and float(r["e2e_speedup"]) > 0:
                full = (float(r["unsharded_select_ms"]) + float(r["unsharded_ms"])) / float(r["e2e_speedup"])
            else:
                full = sel + _f(r, "select_comm_ms", 0.0) + float(r["total_ms"])
            attn = _f(r, "local_ms_max", _f(r, "local_ms", _f(r, "attn_ms", 0.0)))
            out.append(dict(base, select_ms=sel, attn_ms=attn, comm_ms=full - sel - attn, total_ms=full,
                            shard_union_max=_shard_max(r), source="sharded"))
            if r["collective"] == "allgather" and _has(r, "unsharded_ms") and _has(r, "unsharded_select_ms"):
                us, ua = float(r["unsharded_select_ms"]), float(r["unsharded_ms"])
                out.append(dict(base, world=1, collective=None, select_ms=us, attn_ms=ua, comm_ms=0.0,
                                total_ms=us + ua, source="sharded_unsharded"))
            continue
        sel, attn, comm = _f(r, "select_ms", 0.0), _f(r, "attn_ms", 0.0), _f(r, "comm_ms", 0.0)
        total = _f(r, "step_ms", _f(r, "total_ms", sel + attn + comm))     # step_ms = whole step when present
        out.append(dict(base, select_ms=sel, attn_ms=attn, comm_ms=comm if world > 1 else 0.0, total_ms=total,
                        shard_union_max=_shard_max(r) if world > 1 else None))
    if skipped:
        warnings.warn(f"skipped {skipped} bench_sharded row(s) without selection timing (--select none): "
                      "their total_ms is attention only, not a full decode step")
    return out


def filter_rows(rows, *, gpu=None, method=None, page=64, graphs="yes", select="pages", collective="allgather"):
    """Keep comparable rows: one page size, CUDA-graph timings, page selection, one collective.
    A row without the field (None) passes that filter (crossover rows need not carry select/collective)."""
    def ok(v, want):
        return want is None or v is None or v == want
    return [r for r in normalize_rows(rows)
            if gpu_matches(r["gpu"], gpu) and (method is None or r["method"] == method)
            and ok(r["page"], page) and ok(r["graphs"], graphs) and ok(r["select"], select)
            and ok(r["collective"], collective)]


def split_holdout(rows, frac, seed=0):
    """(train, test) with a random `frac` of the (prefix_len, siblings) cells held out whole."""
    rows = list(rows)
    if frac <= 0:
        return rows, []
    key = lambda r: (int(float(r["prefix_len"])), int(float(r["siblings"])))  # noqa: E731
    cells = sorted({key(r) for r in rows})
    k = min(len(cells) - 1, max(1, round(frac * len(cells))))
    test = set(random.Random(seed).sample(cells, k)) if k > 0 else set()
    return [r for r in rows if key(r) not in test], [r for r in rows if key(r) in test]


# ------------------------------------------------------------------------------------------------ fitting

def nnls(A, b, max_iter=None):
    """Lawson-Hanson non-negative least squares: argmin ||Ax - b|| s.t. x >= 0."""
    m, n = A.shape
    x, P = np.zeros(n), np.zeros(n, bool)
    tol = 10 * np.finfo(float).eps * np.abs(A).sum(0).max() * max(m, n)
    w = A.T @ (b - A @ x)
    for _ in range(max_iter or 3 * n + 10):
        if P.all() or not (w[~P] > tol).any():
            break
        P[np.argmax(np.where(P, -np.inf, w))] = True
        while True:
            s = np.zeros(n)
            s[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if (s[P] > 0).all():
                break
            neg = P & (s <= 0)
            alpha = np.min(x[neg] / (x[neg] - s[neg]))
            x = x + alpha * (s - x)
            P &= x > tol
            x[~P] = 0.0
        x = s
        w = A.T @ (b - A @ x)
    return x


def features(L, n, U, d, comm_d=None) -> dict:
    """{feature name: value} for one layer of one step; comm_d = whose communication terms apply (default d)."""
    x = dict(zip(FEATURES, (1.0, L / d, n * L / d, U, n * U)))
    if d > 1:
        cf, cn = comm_names(d if comm_d is None else comm_d)
        x[cf], x[cn] = 1.0, float(n)
    return x


@dataclass
class PrecisionParams:
    coef: dict                       # feature name -> per-layer ms coefficient (FEATURES + per-d comm terms)
    worlds: list                     # world sizes with fitted rows
    imbalance: dict                  # d -> rho_d (d > 1)
    n_rows: int = 0
    ranges: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)

    def to_json(self):
        return dict(coef=self.coef, worlds=self.worlds, imbalance={str(k): v for k, v in self.imbalance.items()},
                    n_rows=self.n_rows, ranges=self.ranges, dropped=self.dropped)

    @classmethod
    def from_json(cls, d):
        return cls(coef=dict(d["coef"]), worlds=[int(w) for w in d["worlds"]],
                   imbalance={int(k): float(v) for k, v in d["imbalance"].items()}, n_rows=d.get("n_rows", 0),
                   ranges=d.get("ranges", {}), dropped=d.get("dropped", []))


def _row_U(r):
    d = r["world"]
    if d > 1 and r.get("shard_union_max"):
        return float(r["shard_union_max"])
    return r["union_pages"] / d


def _fit_precision(rows, model: ModelSpec) -> PrecisionParams:
    worlds = sorted({r["world"] for r in rows})
    names = feature_names([d for d in worlds if d > 1])
    X = np.array([[f.get(k, 0.0) for k in names]
                  for f in (features(r["prefix_len"], r["siblings"], _row_U(r), r["world"]) for r in rows)])
    y = np.array([r["total_ms"] for r in rows], dtype=float)
    if (y <= 0).any():
        raise ValueError("cost model fit: total_ms must be > 0")
    keep = np.abs(X).max(0) > 0
    Xw = X[:, keep] / y[:, None]                    # relative-error weights
    scale = np.linalg.norm(Xw, axis=0)
    scale[scale == 0] = 1.0
    sol = nnls(Xw / scale, np.ones_like(y)) / scale
    coef = dict.fromkeys(names, 0.0)
    for name, v in zip(np.array(names)[keep], sol):
        coef[str(name)] = float(v)
    imb = {}
    for d in worlds:
        if d > 1:
            ratios = [r["shard_union_max"] * d / r["union_pages"] for r in rows
                      if r["world"] == d and r.get("shard_union_max")]
            imb[d] = float(statistics.median(ratios)) if ratios else 1.0
    rng = lambda k: [min(r[k] for r in rows), max(r[k] for r in rows)]  # noqa: E731
    return PrecisionParams(coef=coef, worlds=worlds, imbalance=imb, n_rows=len(rows),
                           ranges=dict(prefix_len=rng("prefix_len"), siblings=rng("siblings"),
                                       union_pages=rng("union_pages")),
                           dropped=[f for f, k in zip(names, keep) if not k])


def _pick(values, want, what, default=None):
    if want is not None:
        return want
    if len(values) == 1:
        return next(iter(values))
    if default in values:
        return default
    raise ValueError(f"cost model fit: rows hold several {what}s {sorted(values)}; pass {what}=...")


# ------------------------------------------------------------------------------------------------ model

class CostModel:
    def __init__(self, gpu: str, method: str, params: dict, model: ModelSpec = QWEN25_7B_1M, meta=None):
        self.gpu, self.method, self.params, self.model = gpu, method, params, model
        self.num_layers = model.num_layers
        self.meta = meta or {}

    # -------------------------------------------------------------------------------------------- fit
    @classmethod
    def fit(cls, rows, *, gpu=None, method=None, model: ModelSpec = QWEN25_7B_1M) -> "CostModel":
        rows = [r for r in normalize_rows(rows) if gpu_matches(r["gpu"], gpu)]
        gpus = {r["gpu"] for r in rows}
        if len(gpus) > 1:
            raise ValueError(f"cost model fit: rows from several gpus {sorted(gpus)}; pass gpu=...")
        if rows:
            method = _pick({r["method"] for r in rows}, method, "method", PLAN_METHOD)
            rows = [r for r in rows if r["method"] == method]
        if not rows:
            raise ValueError(f"cost model fit: no rows for gpu={gpu!r} method={method!r}")
        by_p = {}
        for r in rows:
            by_p.setdefault(r["kv_dtype"], []).append(r)
        params = {p: _fit_precision(rs, model) for p, rs in sorted(by_p.items())}
        return cls(next(iter(gpus)), method, params, model)

    @property
    def precisions(self):
        return list(self.params)

    def fitted_worlds(self, precision) -> list:
        return list(self._params(precision).worlds)

    def _params(self, precision) -> PrecisionParams:
        if precision not in self.params:
            raise KeyError(f"cost model ({self.gpu}, {self.method}) has no fit for precision {precision!r}; "
                           f"fitted: {self.precisions}")
        return self.params[precision]

    # -------------------------------------------------------------------------------------------- predict
    def per_layer_ms(self, prefix_len, siblings, union_pages, precision, d, *, allow_extrapolate=False,
                     shard_union_max=None) -> float:
        p = self._params(precision)
        if d not in p.worlds:
            split = [w for w in p.worlds if w > 1]
            why = (f"d={d}: no communication rows fitted for {precision} (fitted world sizes {p.worlds})"
                   if d > 1 and not split else
                   f"d={d} is outside the fitted world sizes {p.worlds} for {precision}")
            if not allow_extrapolate:
                raise ExtrapolationError(f"cost model ({self.gpu}, {self.method}): {why}; measure it or pass "
                                         "allow_extrapolate=True")
            warnings.warn(f"cost model extrapolating: {why}")
        split = [w for w in p.worlds if w > 1]
        comm_d = d if d in p.worlds or not split else max(split)
        if d > 1 and shard_union_max:
            U = float(shard_union_max)
        else:
            rho = p.imbalance.get(d, p.imbalance.get(comm_d, 1.0)) if d > 1 else 1.0
            U = union_pages * rho / d
        x = features(prefix_len, siblings, U, d, comm_d)
        return float(sum(p.coef.get(f, 0.0) * v for f, v in x.items()))

    def predict_ms(self, prefix_len, siblings, union_pages, precision, d, *, allow_extrapolate=False) -> float:
        """One decode step, ALL layers, selection + attention + communication (ms). union_pages = mean per-layer
        union of the group's selections (64-token pages)."""
        return self.num_layers * self.per_layer_ms(prefix_len, siblings, union_pages, precision, d,
                                                   allow_extrapolate=allow_extrapolate)

    # -------------------------------------------------------------------------------------------- validate
    def validate(self, rows, *, allow_extrapolate=False, tie_margin=0.05) -> dict:
        """Row MAPE (per layer = per step, the scale cancels), MAPE per d, and crossover agreement: over the
        (prefix_len, siblings, overlap, precision) cells measured at >= 2 world sizes, the fraction where argmin_d
        of the prediction equals argmin_d of the measurement. Cell step times are num_layers * mean over the
        sampled layers (prediction uses each row's own union, like the measurement).
        Also: decisive_agreement = agreement over the cells whose measured runner-up is >= tie_margin slower than
        the winner (near-ties excluded); crossover_regret = mean / max of measured T(predicted winner) / measured
        T(best) - 1, the latency a scheduler using the model actually loses."""
        skipped = dict(method=0, gpu=0, precision=0, unfitted=0)
        errs, per_d, cells = [], {}, {}
        for r in normalize_rows(rows):
            if r["method"] != self.method:
                skipped["method"] += 1
                continue
            if r["gpu"] != self.gpu:
                skipped["gpu"] += 1
                continue
            if r["kv_dtype"] not in self.params:
                skipped["precision"] += 1
                continue
            d = r["world"]
            if d not in self.params[r["kv_dtype"]].worlds and not allow_extrapolate:
                skipped["unfitted"] += 1
                continue
            pred = self.per_layer_ms(r["prefix_len"], r["siblings"], r["union_pages"], r["kv_dtype"], d,
                                     allow_extrapolate=allow_extrapolate)
            e = abs(pred - r["total_ms"]) / r["total_ms"]
            errs.append(e)
            per_d.setdefault(d, []).append(e)
            c = cells.setdefault((r["prefix_len"], r["siblings"], r["overlap"], r["kv_dtype"]), {})
            c.setdefault(d, []).append((r["total_ms"], pred, r["union_pages"]))
        out_cells, agree, decisive, regret = [], [], [], []
        for (L, n, ov, p), by_d in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
            meas = {d: self.num_layers * statistics.fmean(t[0] for t in v) for d, v in sorted(by_d.items())}
            pred = {d: self.num_layers * statistics.fmean(t[1] for t in v) for d, v in sorted(by_d.items())}
            wm, wp = min(meas, key=meas.get), min(pred, key=pred.get)
            ok = (wm == wp) if len(meas) > 1 else None
            srt = sorted(meas.values())
            margin = srt[1] / srt[0] - 1 if len(srt) > 1 else None
            reg = meas[wp] / meas[wm] - 1 if ok is not None else None
            if ok is not None:
                agree.append(ok)
                regret.append(reg)
                if margin >= tie_margin:
                    decisive.append(ok)
            out_cells.append(dict(prefix_len=L, siblings=n, overlap=ov, precision=p,
                                  union_pages=statistics.fmean(t[2] for v in by_d.values() for t in v),
                                  measured_ms=meas, predicted_ms=pred, winner_measured=wm, winner_predicted=wp,
                                  agree=ok, margin_measured=margin, regret=reg))
        return dict(n_rows=len(errs), mape=float(statistics.fmean(errs)) if errs else None,
                    per_d_mape={d: float(statistics.fmean(v)) for d, v in sorted(per_d.items())},
                    max_ape=float(max(errs)) if errs else None,
                    crossover_agreement=(sum(agree) / len(agree)) if agree else None,
                    n_crossover_cells=len(agree),
                    decisive_agreement=(sum(decisive) / len(decisive)) if decisive else None,
                    n_decisive_cells=len(decisive), tie_margin=tie_margin,
                    crossover_regret=dict(mean=float(statistics.fmean(regret)), max=float(max(regret)))
                    if regret else None, cells=out_cells, skipped=skipped)

    # -------------------------------------------------------------------------------------------- report / io
    def describe(self) -> list[str]:
        lines = [f"cost model  gpu={self.gpu}  method={self.method}  layers={self.num_layers}"]
        for p, pp in self.params.items():
            imb = ", ".join(f"d={d}: {v:.2f}" for d, v in pp.imbalance.items()) or "-"
            lines.append(f"  [{p}] rows={pp.n_rows} worlds={pp.worlds} imbalance rho {imb} "
                         f"L={pp.ranges.get('prefix_len')} n={pp.ranges.get('siblings')}")
            for f, v in pp.coef.items():
                s, unit = UNITS[f.split("@")[0]]
                tag = " (not fitted)" if f in pp.dropped else ""
                lines.append(f"      {f:14s} {v * s:10.4f} {unit}{tag}")
        return lines

    def to_json(self, path=None) -> dict:
        d = dict(kind="sibylkv.cost_model", version=2, gpu=self.gpu, method=self.method,
                 num_layers=self.num_layers,
                 model=dict(num_layers=self.model.num_layers, num_q_heads=self.model.num_q_heads,
                            num_kv_heads=self.model.num_kv_heads, head_dim=self.model.head_dim,
                            weight_bytes=self.model.weight_bytes),
                 params={p: pp.to_json() for p, pp in self.params.items()},
                 meta=self.meta)
        if path is not None:
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(path).write_text(json.dumps(d, indent=1, default=_jsonable))
        return d

    @classmethod
    def from_json(cls, src) -> "CostModel":
        if isinstance(src, (str, os.PathLike)) and not str(src).lstrip().startswith("{"):
            src = json.loads(pathlib.Path(src).read_text())
        elif isinstance(src, str):
            src = json.loads(src)
        m = src["model"]
        model = ModelSpec(num_layers=m["num_layers"], num_q_heads=m["num_q_heads"], num_kv_heads=m["num_kv_heads"],
                          head_dim=m["head_dim"], weight_bytes=m["weight_bytes"])
        params = {p: PrecisionParams.from_json(v) for p, v in src["params"].items()}
        return cls(src["gpu"], src["method"], params, model, meta=src.get("meta"))


def jsonable(x):
    """dict keys -> str, tuples -> lists, numpy scalars -> Python, non-finite floats -> None."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    raise TypeError(f"not JSON serialisable: {type(x)}")
