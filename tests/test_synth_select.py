"""Synthetic sibling selections with a controlled union factor (sibylkv.synth_select) and the crossover-grid flags of
scripts/bench_kernels.py / scripts/bench_sharded.py (--overlap, --union-factor, --prefix-lens, multi --kv-dtype).
CPU tests run everywhere; the GPU tests (bench_kernels synthetic run, 2-GPU bench_sharded) are skipped without
CUDA + FlashInfer and run at the start of scripts/zaratan_crossover.sbatch."""
import argparse
import csv
import importlib.util
import pathlib

import pytest
import torch
import torch.multiprocessing as mp

from sibylkv import synth_select as ss
from test_sharded_bench import _bench_worker, _free_port, _tiny_recording

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
CROSSOVER_COLS = {"gpu", "world", "prefix_len", "siblings", "kv_dtype", "method", "overlap_mode", "union_pages",
                  "union_factor", "select_ms", "attn_ms", "comm_ms", "total_ms", "step_ms", "graphs"}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_flashinfer():
    try:
        import flashinfer  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


gpu_fi = pytest.mark.skipif(not (torch.cuda.is_available() and _has_flashinfer()), reason="needs CUDA + FlashInfer")
two_gpus = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2 and _has_flashinfer()),
                              reason="needs 2 GPUs + FlashInfer")


# ---------------------------------------------------------------- synth_pages
def _check_valid(pages, n, num_pages, budget):
    assert len(pages) == n
    for p in pages:
        assert p.dtype == torch.long and p.dim() == 1 and p.numel() == budget
        assert bool((p[1:] > p[:-1]).all())                       # sorted, unique
        assert int(p.min()) >= 0 and int(p.max()) < num_pages     # in range


# Qwen2.5-7B-1M grid: page 64, k = 1/32 of pages -> 32 / 64 / 128 pages per sibling at 64K / 128K / 256K
@pytest.mark.parametrize("num_pages", [1024, 2048, 4096])
@pytest.mark.parametrize("n", [4, 8, 16, 32])
@pytest.mark.parametrize("uf", [1.0, 1.25, 2.0, 3.5, 4.0])
def test_union_factor_within_5pct_and_valid_pages(num_pages, n, uf):
    budget = ss.budget_pages(num_pages, 1 / 32)
    pages = ss.synth_pages(num_pages, n, budget, uf, torch.Generator().manual_seed(n))
    _check_valid(pages, n, num_pages, budget)
    union = torch.unique(torch.cat(pages)).numel()
    assert abs(union / budget - uf) <= 0.05 * uf
    mask = ss.pages_mask(pages, num_pages)
    assert mask.shape == (n, num_pages) and mask.dtype == torch.bool
    assert ss.union_factor(mask) == pytest.approx(union / budget)


@pytest.mark.parametrize("n,uf", [(5, 2.7), (12, 9.9), (3, 1.01), (32, 31.0)])
def test_odd_factors_and_small_budgets(n, uf):
    num_pages, budget = 700, 21
    pages = ss.synth_pages(num_pages, n, budget, uf, torch.Generator().manual_seed(3))
    _check_valid(pages, n, num_pages, budget)
    union = torch.unique(torch.cat(pages)).numel()
    assert union == round(uf * budget)
    assert abs(union / budget - uf) <= 0.05 * uf


def test_extremes_identical_and_disjoint():
    same = ss.synth_pages(256, 6, 10, 1.0, torch.Generator().manual_seed(0))
    assert all(torch.equal(p, same[0]) for p in same)
    disjoint = ss.synth_pages(256, 6, 10, 6.0, torch.Generator().manual_seed(0))
    assert torch.unique(torch.cat(disjoint)).numel() == 60
    one = ss.synth_pages(100, 1, 7, 1.0)
    _check_valid(one, 1, 100, 7)


def test_shared_core_then_private_pages():
    """High overlap is a common core every sibling holds plus a few private pages each."""
    pages = ss.synth_pages(1024, 8, 32, 1.25, torch.Generator().manual_seed(1))
    common = set(pages[0].tolist()).intersection(*[set(p.tolist()) for p in pages[1:]])
    assert len(common) >= 32 - 10                                  # core c = floor((8*32-40)/7) = 30


def test_deterministic_given_generator():
    a = ss.synth_pages(512, 8, 16, 2.0, torch.Generator().manual_seed(7))
    b = ss.synth_pages(512, 8, 16, 2.0, torch.Generator().manual_seed(7))
    c = ss.synth_pages(512, 8, 16, 2.0, torch.Generator().manual_seed(8))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not all(torch.equal(x, y) for x, y in zip(a, c))


@pytest.mark.parametrize("args", [
    (100, 4, 10, 0.9),      # union smaller than one sibling's budget
    (100, 4, 10, 4.5),      # more than fully disjoint
    (100, 4, 30, 4.0),      # 120 distinct pages do not exist
    (100, 4, 0, 1.0),       # empty budget
    (100, 4, 101, 1.0),     # budget larger than the prefix
    (100, 0, 10, 1.0),      # no siblings
])
def test_infeasible_requests_raise(args):
    with pytest.raises(ValueError):
        ss.synth_pages(*args)


def test_budget_pages():
    assert ss.budget_pages(1024, 1 / 32) == 32
    assert ss.budget_pages(4097, 1 / 32) == 128
    assert ss.budget_pages(10, 1 / 32) == 1


# ---------------------------------------------------------------- modes / sources / selection
def _ns(**kw):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", nargs="+", default=None)
    ss.add_synth_args(ap)
    a = ap.parse_args([])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_overlap_modes_defaults():
    assert ss.overlap_modes(_ns()) == [("low", 3.5), ("mid", 2.0), ("high", 1.25)]
    assert ss.overlap_modes(_ns(replay=["x.pt"])) == [("recorded", None)]
    assert ss.overlap_modes(_ns(replay=["x.pt"], overlap=["recorded", "high"])) == [("recorded", None), ("high", 1.25)]
    assert ss.overlap_modes(_ns(union_factor=[1.5, 3.0])) == [("uf1.5", 1.5), ("uf3", 3.0)]
    assert ss.overlap_modes(_ns(overlap=["mid"], union_factor=[6.0])) == [("mid", 2.0), ("uf6", 6.0)]
    with pytest.raises(ValueError):
        ss.overlap_modes(_ns(overlap=["recorded"]))               # recorded needs --replay


def test_synthetic_sources_and_selection():
    a = _ns(prefix_lens=[1000, 2048], page=16, budget_frac=0.125)
    srcs = list(ss.iter_sources(a))
    assert [(s.setting, s.prefix_len, s.num_pages, s.budget) for s in srcs] == [
        ("synth_P1000_b16", 1000, 63, 8), ("synth_P2048_b16", 2048, 128, 16)]
    s = srcs[1]
    assert s.topk == 16 * 16 and s.pages is None and s.max_siblings is None
    sel, uf_req = ss.selection(s, n=4, layer=0, step_index=0, mode=("low", 3.5), seed=0)
    assert sel.shape == (4, 128) and sel.dtype == torch.bool and uf_req == 3.5
    assert (sel.sum(1) == 16).all() and abs(ss.union_factor(sel) - 3.5) <= 0.05 * 3.5
    again, _ = ss.selection(s, n=4, layer=0, step_index=0, mode=("low", 3.5), seed=0)
    assert torch.equal(sel, again)                                  # every rank draws the same selection
    other, _ = ss.selection(s, n=4, layer=1, step_index=0, mode=("low", 3.5), seed=0)
    assert not torch.equal(sel, other)
    clamp, uf2 = ss.selection(s, n=2, layer=0, step_index=0, mode=("low", 3.5), seed=0)
    assert uf2 == 2.0 and ss.union_factor(clamp) == 2.0             # a level above n is clamped to n (disjoint)


def test_replay_source_recorded_and_synthetic(tmp_path):
    path = _tiny_recording(tmp_path)                                 # 13 pages of 16, 4 siblings
    a = _ns(replay=[str(path)], overlap=["recorded", "high"], budget_frac=0.25)
    (s,) = list(ss.iter_sources(a))
    assert (s.setting, s.prefix_len, s.page, s.num_pages, s.max_siblings, s.budget) == ("tiny", 200, 16, 13, 4, 3)
    rec = torch.load(path)["tiny"]["pages"]
    sel, uf = ss.selection(s, n=2, layer=1, step_index=1, mode=("recorded", None), seed=0)
    assert uf is None and torch.equal(sel, rec[1, 1, :2].bool())
    sel, uf = ss.selection(s, n=4, layer=1, step_index=1, mode=("high", 1.25), seed=0)
    assert sel.shape == (4, 13) and (sel.sum(1) == 3).all()
    assert ss.selection(s, n=8, layer=0, step_index=0, mode=("recorded", None), seed=0) is None   # > recorded


# ---------------------------------------------------------------- bench_sharded (CPU, gloo)
def _sharded(tmp_path, world, args):
    out = tmp_path / "out.csv"
    argv = ["--q-heads", "4", "--kv-heads", "2", "--head-dim", "16", "--warmup", "1", "--iters", "2", "--cpu",
            "--out", str(out), *args]
    mp.spawn(_bench_worker, args=(world, _free_port(), argv), nprocs=world, join=True)
    with open(out) as f:
        return list(csv.DictReader(f))


def test_bench_sharded_synthetic_grid(tmp_path):
    rows = _sharded(tmp_path, 2, ["--prefix-lens", "1024", "2000", "--page", "16", "--budget-frac", "0.125",
                                  "--siblings", "2", "4", "--layers", "0", "--overlap", "low", "high",
                                  "--union-factor", "1.5", "--collectives", "allgather", "--select", "pages"])
    assert len(rows) == 2 * 2 * 3                                  # lengths x siblings x (low, high, uf1.5)
    assert CROSSOVER_COLS <= set(rows[0]), CROSSOVER_COLS - set(rows[0])
    for r in rows:
        n = int(r["siblings"])
        assert r["world"] == "2" and r["overlap_mode"] in ("low", "high", "uf1.5")
        req = float(r["union_factor_req"])
        assert req == min({"low": 3.5, "high": 1.25, "uf1.5": 1.5}[r["overlap_mode"]], n)
        assert abs(float(r["union_factor"]) - req) <= 0.05 * req
        assert int(r["union_pages"]) == round(float(r["union_factor"]) * float(r["pages_per_sibling"]))
        assert float(r["max_err"]) <= 2e-2 and r["select_match"] == "1.0000"
        step = float(r["select_ms"]) + float(r["select_comm_ms"]) + float(r["total_ms"])
        assert float(r["step_ms"]) >= float(r["total_ms"]) > 0 and float(r["step_ms"]) <= step + 1e-3
        assert float(r["attn_ms"]) > 0 and float(r["comm_ms"]) >= 0


def test_bench_sharded_multi_kv_dtype(tmp_path):
    rows = _sharded(tmp_path, 2, ["--prefix-lens", "1024", "--page", "16", "--budget-frac", "0.125",
                                  "--siblings", "4", "--layers", "0", "--overlap", "mid",
                                  "--collectives", "reduce_scatter", "--method", "sibyl_fi_union",
                                  "--kv-dtype", "bf16", "fp8_token_head"])
    assert [r["kv_dtype"] for r in rows] == ["bf16", "fp8_token_head"]
    assert rows[0]["fp8_err"] == "" and 0 < float(rows[1]["fp8_err"]) <= 5e-2
    assert all(r["select_ms"] == "" and r["step_ms"] == r["total_ms"] for r in rows)


def test_bench_sharded_replay_default_is_recorded(tmp_path):
    rows = _sharded(tmp_path, 2, ["--replay", str(_tiny_recording(tmp_path)), "--siblings", "4", "--layers", "0",
                                  "--step-index", "1", "--collectives", "allgather"])
    (r,) = rows
    assert r["overlap_mode"] == "recorded" and r["union_factor_req"] == "" and r["setting"] == "tiny"


def test_bench_sharded_args():
    mod = _load("bench_sharded")
    a = mod.parse_args([])                                          # no --replay: synthetic grid
    assert a.replay is None and a.kv_dtypes == ["bf16"] and a.kv_dtype == "bf16" and ss.overlap_modes(a)[0] == ("low", 3.5)
    with pytest.raises(SystemExit):
        mod.parse_args(["--kv-dtype", "bf16", "fp8"])               # sibyl (Triton) is bf16 only


# ---------------------------------------------------------------- bench_kernels (args on CPU, run on GPU)
def test_bench_kernels_args():
    mod = _load("bench_kernels")
    a = mod.parse_args(["--replay", "x.pt"])
    assert a.kv_dtypes == ["bf16"] and a.methods == list(mod.METHODS) and (a.warmup, a.iters) == (5, 20)
    assert ss.overlap_modes(a) == [("recorded", None)]
    b = mod.parse_args(["--prefix-lens", "65536", "--methods", "sibyl_fi_union", "--kv-dtype", "bf16",
                        "fp8_token_head", "--overlap", "high"])
    assert b.replay is None and b.methods == ["sibyl_fi_union"] and ss.overlap_modes(b) == [("high", 1.25)]
    with pytest.raises(SystemExit):
        mod.parse_args(["--methods", "nope"])


@gpu_fi
def test_bench_kernels_synthetic_gpu(tmp_path):
    mod = _load("bench_kernels")
    out = tmp_path / "k.csv"
    mod.main(["--prefix-lens", "8192", "--siblings", "4", "8", "--layers", "0", "--overlap", "low", "high",
              "--methods", "sibyl", "sibyl_fi_union", "--kv-dtype", "bf16", "fp8_token_head", "--select", "pages",
              "--cuda-graphs", "--warmup", "1", "--iters", "3", "--out", str(out)])
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert CROSSOVER_COLS <= set(rows[0])
    # sibyl (Triton, bf16) is timed once; sibyl_fi_union once per kv dtype
    assert len(rows) == 2 * 2 * (1 + 2)
    for r in rows:
        assert r["world"] == "1" and float(r["comm_ms"]) == 0 and r["graphs"] == "yes"
        req = float(r["union_factor_req"])
        assert abs(float(r["union_factor"]) - req) <= 0.05 * req
        assert float(r["step_ms"]) == pytest.approx(float(r["total_ms"]))


@two_gpus
def test_bench_sharded_synthetic_two_gpus(tmp_path):
    out = tmp_path / "s.csv"
    argv = ["--prefix-lens", "8192", "--siblings", "4", "8", "--layers", "0", "--overlap", "low", "high",
            "--method", "sibyl_fi_union", "--kv-dtype", "bf16", "fp8_token_head", "--select", "pages",
            "--fused-merge", "--cuda-graphs", "--warmup", "1", "--iters", "3", "--out", str(out)]
    mp.spawn(_bench_worker, args=(2, _free_port(), argv), nprocs=2, join=True)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert CROSSOVER_COLS <= set(rows[0])
    assert len(rows) == 2 * 2 * 2 * 2                               # n x overlap x kv x collective
    for r in rows:
        assert r["world"] == "2" and r["backend"] == "nccl" and r["graphs"] == "yes"
        assert float(r["max_err"]) <= 2e-2 and r["select_match"] == "1.0000"
