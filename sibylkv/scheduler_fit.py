"""Fit the scheduler's cost-model constants from measured benchmark CSVs.

Per layer, one decode step (times in ms in the CSVs, seconds on ClusterSpec):

  attention  (bench_kernels.py, method sibyl)  attn_ms   = attn_fixed + fetched_bytes / fetch_bw
             fetched_bytes = union_pages * page * kv_bytes_per_token_per_layer
  selection  (bench_kernels.py, method sibyl)  select_ms - scan = select_fixed + select_per_sibling * n
             scan = the model's own indexer-key scan term (prefix_len * indexer_key_bytes / hbm_bw), which
             step_cost already charges, so it is subtracted to avoid counting it twice
  link       (bench_sharded.py, one collective) comm_ms  = latency + payload_bytes * (W-1)/W / link_bw
             payload_bytes = n * Hq * (D+1) * 4 per rank (the packed fp32 (out, lse) partials it sends)
  merge      (bench_sharded.py, allgather rows) merge_fixed = median merge_ms (LSE merge compute)

fitted_cluster() turns the fits into a ClusterSpec that step_cost / Scheduler use directly.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import statistics
import warnings
from dataclasses import dataclass, field

import numpy as np

from .quant import BYTES_PER_ELEM
from .scheduler import ClusterSpec, GroupFeatures, ModelSpec, step_cost


class InsufficientDataError(ValueError):
    """Too few rows / distinct x values to fit a line."""


@dataclass
class LinearFit:
    """y = intercept + slope * x by least squares."""
    intercept: float
    slope: float
    r2: float
    n_points: int
    residuals: list = field(default_factory=list)
    y_mean: float = float("nan")

    def predict(self, x):
        return self.intercept + self.slope * np.asarray(x, dtype=float)

    def summary(self):
        res = np.abs(np.asarray(self.residuals, dtype=float))
        return dict(intercept=self.intercept, slope=self.slope, r2=self.r2, n_points=self.n_points,
                    max_abs_residual=float(res.max()) if res.size else 0.0,
                    rms_residual=float(np.sqrt((res ** 2).mean())) if res.size else 0.0)


def linear_fit(x, y, what="fit", min_distinct=2) -> LinearFit:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"{what}: x and y must be 1-D and the same length")
    distinct = len(np.unique(x))
    if distinct < min_distinct or len(x) < 2:
        raise InsufficientDataError(
            f"{what}: need >= {min_distinct} distinct x values to fit a slope, got {distinct} "
            f"({len(x)} rows); measure more sibling counts / page budgets / world sizes")
    A = np.stack([np.ones_like(x), x], 1)
    (b0, b1), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = b0 + b1 * x
    res = y - pred
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((res ** 2).sum()) / ss_tot if ss_tot > 0 else 1.0
    return LinearFit(float(b0), float(b1), r2, len(x), [float(r) for r in res], float(np.mean(y)))


# ------------------------------------------------------------------------------------------------ inputs

def read_csvs(paths) -> list[dict]:
    if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__"):
        paths = [paths]
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def kv_bytes_per_token_per_layer(m: ModelSpec, precision="bf16") -> float:
    return 2 * m.num_kv_heads * m.head_dim * BYTES_PER_ELEM[precision]


def method_rows(rows, method="sibyl"):
    return [r for r in rows if r.get("method") == method]


def overlap_from_union_factor(uf: float, n: int) -> float:
    """Inverse of scheduler.union_factor: uf = 1 + (n-1)(1-o)  ->  o = 1 - (uf-1)/(n-1)."""
    if n <= 1:
        return 1.0
    return 1.0 - (uf - 1.0) / (n - 1)


def row_union_factor(r) -> float:
    return float(r["union_pages"]) / float(r["pages_per_sibling"])


def measured_overlap(rows) -> dict:
    """{n: mean overlap} over the sibyl rows, from each row's union_pages / pages_per_sibling."""
    by_n = {}
    for r in method_rows(rows):
        n = int(r["siblings"])
        by_n.setdefault(n, []).append(overlap_from_union_factor(row_union_factor(r), n))
    return {n: float(statistics.fmean(v)) for n, v in sorted(by_n.items())}


def scan_ms_per_layer(prefix_len, m: ModelSpec, c: ClusterSpec) -> float:
    """step_cost's indexer-key scan term for one layer, d = 1, in ms."""
    return prefix_len * m.indexer_key_bytes_per_token / c.hbm_bw * 1e3


# ------------------------------------------------------------------------------------------------ fits

def fit_attention(rows, m: ModelSpec, method="sibyl") -> LinearFit:
    """attn_ms vs fetched bytes; slope is ms/byte, so fetch_bw = 1e3 / slope bytes/s."""
    rs = method_rows(rows, method)
    kvb = kv_bytes_per_token_per_layer(m)
    x = [int(r["union_pages"]) * int(r["page"]) * kvb for r in rs]
    y = [float(r["attn_ms"]) for r in rs]
    return linear_fit(x, y, "attention (attn_ms vs fetched bytes)")


def fit_selection(rows, m: ModelSpec, c: ClusterSpec, method="sibyl") -> LinearFit:
    """(select_ms - modelled scan) vs n siblings; intercept/slope in ms."""
    rs = method_rows(rows, method)
    x = [int(r["siblings"]) for r in rs]
    y = [float(r["select_ms"]) - scan_ms_per_layer(int(r["prefix_len"]), m, c) for r in rs]
    return linear_fit(x, y, "selection (select_ms vs siblings)")


def link_payload_bytes(r, m: ModelSpec | None = None) -> float:
    """Bytes one rank sends per merge: bench_sharded's payload_bytes column, else n*Hq*(D+1)*4."""
    if r.get("payload_bytes") not in (None, ""):
        return float(r["payload_bytes"])
    if m is None:
        raise ValueError("sharding CSV has no payload_bytes column; pass the ModelSpec")
    return int(r["siblings"]) * m.num_q_heads * (m.head_dim + 1) * 4


def sharded_rows(rows, collective="allgather"):
    return [r for r in rows if r.get("collective") == collective and int(r["world"]) > 1]


def fit_link(rows, m: ModelSpec | None = None, collective="allgather") -> LinearFit:
    """comm_ms vs payload*(W-1)/W: intercept = latency (ms), slope = ms/byte -> link_bw = 1e3 / slope."""
    rs = sharded_rows(rows, collective)
    x = [link_payload_bytes(r, m) * (int(r["world"]) - 1) / int(r["world"]) for r in rs]
    y = [float(r["comm_ms"]) for r in rs]
    return linear_fit(x, y, f"link (comm_ms vs payload, {collective})")


def fit_merge_ms(rows) -> float:
    """Median LSE-merge compute (ms) of the allgather rows (reduce_scatter fuses it into comm)."""
    rs = sharded_rows(rows, "allgather")
    if not rs:
        raise InsufficientDataError("merge: no allgather rows in the sharding CSV")
    return float(statistics.median(float(r["merge_ms"]) for r in rs))


def fitted_cluster(base: ClusterSpec, attention: LinearFit | None = None, selection: LinearFit | None = None,
                   link: LinearFit | None = None, merge_ms: float | None = None) -> ClusterSpec:
    """base with the fitted terms filled in (ms -> s, ms/byte -> bytes/s). Missing fits keep base values."""
    kw = {}
    if attention is not None:
        if attention.slope <= 0:
            raise ValueError(f"attention fit has non-positive slope {attention.slope:.3e} ms/byte: the data "
                             "cannot resolve a fetch bandwidth (fixed cost dominates); measure larger unions")
        kw.update(attn_fixed_s=max(attention.intercept, 0.0) * 1e-3, fetch_bw=1e3 / attention.slope)
    if selection is not None:
        kw.update(select_fixed_s=selection.intercept * 1e-3, select_per_sibling_s=selection.slope * 1e-3)
    if link is not None:
        if link.slope <= 0:
            # payloads are tiny (< 1 MB), so the collective is latency-bound and its time does not grow with the
            # payload: keep base.link_bw and charge the measured mean time as the two latency rounds step_cost uses
            warnings.warn(f"link fit slope {link.slope:.3e} ms/byte <= 0: latency-bound collective; "
                          f"link_latency = mean comm / 2, link_bw kept at {base.link_bw:.3g} B/s")
            kw.update(link_latency_s=link.y_mean / 2 * 1e-3)
        else:
            kw.update(link_latency_s=max(link.intercept, 0.0) * 1e-3, link_bw=1e3 / link.slope)
    if merge_ms is not None:
        kw.update(merge_fixed_s=merge_ms * 1e-3)
    return dataclasses.replace(base, **kw)


# ------------------------------------------------------------------------------------------------ validation

def row_group(r) -> GroupFeatures:
    """The GroupFeatures whose step_cost fetch equals this row's measured union (union_pages * page tokens)."""
    n = int(r["siblings"])
    return GroupFeatures(n_siblings=n, prefix_len=int(r["prefix_len"]),
                         topk=float(r["pages_per_sibling"]) * int(r["page"]),
                         overlap=overlap_from_union_factor(row_union_factor(r), n))


def validate(rows, m: ModelSpec, c: ClusterSpec, method="sibyl") -> dict:
    """Predict each measured row's per-layer total_ms through step_cost (d=1, bf16); relative errors."""
    out = []
    for r in method_rows(rows, method):
        pred = step_cost(row_group(r), m, c, 1, "bf16") / m.num_layers * 1e3
        meas = float(r["total_ms"])
        out.append(dict(siblings=int(r["siblings"]), layer=r.get("layer"), setting=r.get("setting"),
                        measured_ms=meas, predicted_ms=pred, rel_err=abs(pred - meas) / meas))
    if not out:
        raise InsufficientDataError(f"validation: no {method} rows")
    errs = [o["rel_err"] for o in out]
    return dict(n_rows=len(out), median_rel_err=float(statistics.median(errs)), max_rel_err=float(max(errs)),
                rows=out)


def to_jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x
