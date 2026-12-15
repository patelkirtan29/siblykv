"""CPU tests for the scheduler cost-model fit (sibylkv.scheduler_fit, scripts/fit_scheduler.py)."""
import csv
import dataclasses
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from sibylkv import scheduler_fit as F
from sibylkv.scheduler import (A5000_X2, LLAMA_31_8B, QWEN25_7B_1M, ClusterSpec, GroupFeatures,
                               step_cost, union_factor)

KERNEL_COLS = ["gpu", "setting", "page", "topk", "prefix_len", "siblings", "layer", "pages_per_sibling",
               "union_pages", "num_pages", "group_frac_read", "max_err_vs_fi_sparse", "select", "method",
               "graphs", "select_ms", "attn_ms", "attn_iqr", "total_ms"]
SHARDED_COLS = ["gpu", "world", "backend", "setting", "page", "topk", "prefix_len", "siblings", "layer",
                "step_index", "num_pages", "shard_pages", "union_pages", "union_pages_per_shard",
                "selected_pages_per_shard", "imbalance", "payload_bytes", "collective", "local_ms", "local_ms_max",
                "local_ms_per_rank", "comm_ms", "merge_ms", "total_ms", "total_ms_per_rank", "unsharded_ms",
                "speedup", "max_err", "max_lse_err"]

# ground truth for the synthetic data (ms, ms/byte)
ATTN_FIXED, FETCH_BW = 0.25, 400e9          # fetch_bw in bytes/s
SEL_FIXED, SEL_PER_SIB = 0.20, 0.004
LAT, LINK_BW, MERGE = 0.030, 12e9, 0.015
P = 65578


def kernel_rows(rng, noise=0.0, m=QWEN25_7B_1M, c=A5000_X2):
    kvb = F.kv_bytes_per_token_per_layer(m)
    rows = []
    for page in (16, 64):
        for n in (4, 8, 16, 32):
            for layer in (0, 13, 27):
                pps = float(rng.uniform(150, 900) * 16 / page)
                union = int(min(n * pps, pps * (1 + (n - 1) * rng.uniform(0.1, 0.5)), P // page))
                attn = ATTN_FIXED + union * page * kvb / FETCH_BW * 1e3
                sel = SEL_FIXED + SEL_PER_SIB * n + F.scan_ms_per_layer(P, m, c)
                attn *= 1 + noise * rng.standard_normal()
                sel *= 1 + noise * rng.standard_normal()
                for method in ("fi_shared", "sibyl"):
                    rows.append(dict(gpu="Fake GPU", setting=f"s_b{page}", page=page, topk=2049, prefix_len=P,
                                     siblings=n, layer=layer, pages_per_sibling=round(pps, 1), union_pages=union,
                                     num_pages=-(-P // page), group_frac_read=0.1, max_err_vs_fi_sparse="0",
                                     select="tokens", method=method, graphs="no",
                                     select_ms=round(sel, 6) if method == "sibyl" else 0.0,
                                     attn_ms=round(attn, 6), attn_iqr="0-0",
                                     total_ms=round(attn + (sel if method == "sibyl" else 0.0), 6)))
    return rows


def sharded_rows(rng, noise=0.0, m=QWEN25_7B_1M):
    rows = []
    for n in (4, 8, 16, 32):
        for layer in (0, 13, 27):
            payload = n * m.num_q_heads * (m.head_dim + 1) * 4
            for coll in ("allgather", "reduce_scatter"):
                comm = (LAT + payload * 0.5 / LINK_BW * 1e3) * (1 + noise * rng.standard_normal())
                merge = MERGE if coll == "allgather" else 0.0
                r = {k: 0 for k in SHARDED_COLS}
                r.update(gpu="Fake", world=2, backend="nccl", setting="s", page=64, prefix_len=P, siblings=n,
                         layer=layer, payload_bytes=payload, collective=coll, local_ms=0.3, comm_ms=round(comm, 6),
                         merge_ms=merge, total_ms=0.3 + comm + merge, unsharded_ms=0.5, speedup=1.0)
                rows.append(r)
    return rows


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def as_csv_rows(rows):
    """Round-trip through str so the fit sees what csv.DictReader gives it."""
    return [{k: str(v) for k, v in r.items()} for r in rows]


def test_linear_fit_exact_and_r2():
    x = np.arange(10.0)
    fit = F.linear_fit(x, 3 + 2 * x)
    assert fit.intercept == pytest.approx(3) and fit.slope == pytest.approx(2) and fit.r2 == pytest.approx(1)
    assert max(abs(r) for r in fit.residuals) < 1e-9


@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_fits_recover_known_constants(noise):
    rng = np.random.default_rng(0)
    m, c = QWEN25_7B_1M, A5000_X2
    krows = as_csv_rows(kernel_rows(rng, noise))
    srows = as_csv_rows(sharded_rows(rng, noise))
    tol = 1e-4 if noise == 0 else 0.1
    att = F.fit_attention(krows, m)
    assert att.intercept == pytest.approx(ATTN_FIXED, rel=tol)
    assert 1e3 / att.slope == pytest.approx(FETCH_BW, rel=tol)
    sel = F.fit_selection(krows, m, c)
    assert sel.intercept == pytest.approx(SEL_FIXED, rel=tol)
    assert sel.slope == pytest.approx(SEL_PER_SIB, rel=max(tol, 0.25 if noise else tol))
    link = F.fit_link(srows, m)
    assert link.intercept == pytest.approx(LAT, rel=max(tol, 0.25 if noise else tol))
    assert 1e3 / link.slope == pytest.approx(LINK_BW, rel=max(tol, 0.25 if noise else tol))
    assert F.fit_merge_ms(srows) == pytest.approx(MERGE)
    if noise == 0:
        assert min(att.r2, sel.r2, link.r2) > 0.9999
    cf = F.fitted_cluster(c, att, sel, link, F.fit_merge_ms(srows))
    assert cf.fetch_bw == pytest.approx(1e3 / att.slope) and cf.attn_fixed_s == pytest.approx(att.intercept * 1e-3)
    assert cf.select_per_sibling_s == pytest.approx(sel.slope * 1e-3)
    assert cf.link_bw == pytest.approx(1e3 / link.slope) and cf.merge_fixed_s == pytest.approx(MERGE * 1e-3)
    assert (cf.gpu_mem_bytes, cf.hbm_bw, cf.num_gpus) == (c.gpu_mem_bytes, c.hbm_bw, c.num_gpus)
    # noiseless: step_cost reproduces every measured sibyl total exactly
    if noise == 0:
        v = F.validate(krows, m, cf)
        assert v["max_rel_err"] < 1e-3, v["max_rel_err"]


def test_link_fit_without_payload_column_uses_model():
    rng = np.random.default_rng(1)
    srows = as_csv_rows(sharded_rows(rng))
    for r in srows:
        r.pop("payload_bytes")
    with pytest.raises(ValueError):
        F.fit_link(srows)
    assert 1e3 / F.fit_link(srows, QWEN25_7B_1M).slope == pytest.approx(LINK_BW, rel=1e-6)


def _old_step_cost(g, m, c, d, precision):
    """step_cost as it was before the fitted terms were added."""
    scan = (g.prefix_len / d) * m.indexer_key_bytes_per_token * m.num_layers / c.hbm_bw
    fetched_tokens = min(g.prefix_len, union_factor(g.n_siblings, g.overlap) * g.topk)
    fetch = (fetched_tokens / d) * m.kv_bytes_per_token(precision) / c.hbm_bw
    merge = 0.0
    if d > 1:
        cand = g.n_siblings * g.topk * 12
        partial = g.n_siblings * m.num_q_heads * (m.head_dim + 1) * 4
        merge = m.num_layers * (2 * c.link_latency_s + (cand + partial) * (d - 1) / d / c.link_bw)
    return scan + fetch + merge


@pytest.mark.parametrize("cluster", [ClusterSpec(), ClusterSpec(num_gpus=4, gpu_mem_bytes=80e9), A5000_X2])
@pytest.mark.parametrize("model", [LLAMA_31_8B, QWEN25_7B_1M])
def test_defaults_leave_step_cost_unchanged(cluster, model):
    for n in (1, 4, 32):
        for P in (4096, 64 * 1024, 2 ** 20):
            g = GroupFeatures(n_siblings=n, prefix_len=P, overlap=0.6)
            for d in (1, 2, 4, 8):
                for p in ("bf16", "fp8", "int4"):
                    assert step_cost(g, model, cluster, d, p) == _old_step_cost(g, model, cluster, d, p)


@pytest.mark.parametrize("d", [1, 2, 4])
def test_fixed_terms_add_exactly_layers_times_fixed(d):
    m, c = QWEN25_7B_1M, ClusterSpec()
    g = GroupFeatures(n_siblings=8, prefix_len=128 * 1024)
    cf = dataclasses.replace(c, select_fixed_s=2e-4, select_per_sibling_s=5e-6, attn_fixed_s=3e-4)
    delta = step_cost(g, m, cf, d, "bf16") - step_cost(g, m, c, d, "bf16")
    assert delta == pytest.approx(m.num_layers * (2e-4 + 8 * 5e-6 + 3e-4), rel=1e-12)
    # merge_fixed applies per layer only when sharded
    cm = dataclasses.replace(c, merge_fixed_s=1e-5)
    dm = step_cost(g, m, cm, d, "bf16") - step_cost(g, m, c, d, "bf16")
    assert dm == pytest.approx(m.num_layers * 1e-5 if d > 1 else 0.0, abs=1e-15)
    # fetch_bw replaces hbm_bw for the fetch term only
    cb = dataclasses.replace(c, fetch_bw=c.hbm_bw / 2)
    fetch = min(g.prefix_len, union_factor(g.n_siblings, g.overlap) * g.topk) / d * m.kv_bytes_per_token() / c.hbm_bw
    assert step_cost(g, m, cb, d, "bf16") - step_cost(g, m, c, d, "bf16") == pytest.approx(fetch, rel=1e-9)


def test_insufficient_data_raises():
    with pytest.raises(F.InsufficientDataError):
        F.linear_fit([4, 4, 4], [1.0, 1.1, 0.9])
    with pytest.raises(F.InsufficientDataError):
        F.linear_fit([], [])
    rows = [r for r in as_csv_rows(kernel_rows(np.random.default_rng(0))) if r["siblings"] == "8"]
    with pytest.raises(F.InsufficientDataError, match="selection"):
        F.fit_selection(rows, QWEN25_7B_1M, A5000_X2)
    with pytest.raises(F.InsufficientDataError):
        F.fit_link([], QWEN25_7B_1M)
    with pytest.raises(F.InsufficientDataError):
        F.fit_merge_ms([])


def test_overlap_inverse_roundtrip():
    for n in (2, 4, 32):
        for o in (0.0, 0.3, 0.9, 1.0):
            assert F.overlap_from_union_factor(union_factor(n, o), n) == pytest.approx(o)
    assert F.overlap_from_union_factor(1.0, 1) == 1.0


def _script():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "fit_scheduler.py"
    spec = importlib.util.spec_from_file_location("fit_scheduler", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("with_sharded", [True, False])
def test_script_end_to_end(tmp_path, capsys, with_sharded):
    rng = np.random.default_rng(3)
    kcsv = write_csv(tmp_path / "k.csv", kernel_rows(rng, 0.01), KERNEL_COLS)
    argv = ["--kernels", str(kcsv), "--out", str(tmp_path / "fit.json")]
    if with_sharded:
        argv += ["--sharded", str(write_csv(tmp_path / "s.csv", sharded_rows(rng, 0.01), SHARDED_COLS))]
    out = _script().main(argv)
    res = json.loads(pathlib.Path(out).read_text())
    assert set(res) >= {"gpu", "model", "fits", "cluster", "validation", "grid"}
    assert set(res["fits"]) == {"attention", "selection", "link", "merge_ms"}
    assert (res["fits"]["link"] is not None) == with_sharded
    for k in ("intercept", "slope", "r2", "n_points"):
        assert k in res["fits"]["attention"] and k in res["fits"]["selection"]
    assert {"median_rel_err", "max_rel_err", "n_rows"} <= set(res["validation"])
    assert res["validation"]["median_rel_err"] < 0.05
    rows = res["grid"]["rows"]
    assert len(rows) == 4 * 5 * 4
    assert {r["policy"] for r in rows} == {"sched_latency", "sched_gpu_time", "always_one_gpu", "always_split"}
    assert set(res["grid"]["measured_overlap"]) == {"4", "8", "16", "32"}
    for r in rows:
        assert set(r) >= {"n", "prefix_len", "overlap", "policy", "fits", "shards", "precision", "est_ms_per_step"}
        if r["fits"]:
            assert r["precision"] == "bf16" and r["shards"] in (1, 2) and r["est_ms_per_step"] > 0
        else:
            assert r["shards"] is None
    # on 2x24 GB a 1M-token BF16 prefix of Qwen2.5-7B does not fit anywhere; 64K fits on one GPU
    assert not any(r["fits"] for r in rows if r["prefix_len"] == 2 ** 20)
    assert all(r["fits"] for r in rows if r["prefix_len"] == 64 * 1024)
    printed = capsys.readouterr().out
    assert "R^2" in printed and "does not fit" in printed and "median rel err" in printed


def test_flat_link_time_falls_back_to_latency_only():
    """Real 2-GPU runs: comm time does not grow with the (sub-MB) payload; the fit keeps the base bandwidth and
    charges the mean time as two latency rounds instead of failing."""
    base = ClusterSpec()
    flat = F.LinearFit(intercept=0.19, slope=-6e-8, r2=0.01, n_points=8, y_mean=0.18)
    with pytest.warns(UserWarning, match="latency-bound"):
        c = F.fitted_cluster(base, link=flat)
    assert c.link_bw == base.link_bw
    assert c.link_latency_s == pytest.approx(0.09e-3)


def test_fit_script_filters_kv_dtype(tmp_path):
    """BF16 and FP8 kernel rows must not be fitted together: --kv-dtype keeps one of them."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fit_scheduler", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "fit_scheduler.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [dict(kv_dtype="bf16", x=1), dict(kv_dtype="fp8", x=2), dict(x=3)]
    assert [r["x"] for r in mod._filter(rows, "kv_dtype", "fp8")] == [2]
    assert len(mod._filter(rows, "kv_dtype", None)) == 3
    assert mod.parse_args(["--kernels", "k.csv", "--kv-dtype", "fp8"]).kv_dtype == "fp8"
