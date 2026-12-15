"""Multi-process (gloo, CPU) checks of the sharded LSE merge and of scripts/bench_sharded.py."""
import csv
import importlib.util
import os
import pathlib
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sibylkv import gather_partials, lse_all_gather_merge, lse_reduce_scatter, masked_attention

N, HQ, HKV, D, L = 5, 8, 2, 16, 300
BOUNDS = {2: [(0, 70), (70, 300)], 3: [(0, 40), (40, 210), (210, 300)]}   # deliberately uneven
BENCH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "bench_sharded.py"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _inputs():
    g = torch.Generator().manual_seed(1)
    q = torch.randn(N, HQ, D, generator=g, dtype=torch.float64)
    k = torch.randn(HKV, L, D, generator=g, dtype=torch.float64)
    v = torch.randn(HKV, L, D, generator=g, dtype=torch.float64)
    mask = torch.rand(N, L, generator=g) < 0.2
    mask[0, :70] = False          # sibling 0: nothing on shard 0 (empty partial there)
    mask[0, 100] = True
    mask[1, 40:] = False          # sibling 1: only on the first shard
    mask[1, 5] = True
    mask[2] = False               # sibling 2: selected nothing at all
    return q, k, v, mask


def _merge_worker(rank, world, port, ret):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    q, k, v, mask = _inputs()
    ref, ref_lse = masked_attention(q, k, v, mask)
    lo, hi = BOUNDS[world][rank]
    o, l = masked_attention(q, k[:, lo:hi], v[:, lo:hi], mask[:, lo:hi])
    outs, lses = gather_partials(o, l)
    assert outs.shape == (world, N, HQ, D) and lses.shape == (world, N, HQ)
    out, lse = lse_all_gather_merge(o, l)
    rs_out, rs_lse, sl = lse_reduce_scatter(o, l)
    fin = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), fin)
    errs = [float((out - ref).abs().max()), float((lse[fin] - ref_lse[fin]).abs().max()),
            float((rs_out - ref[sl]).abs().max()) if rs_out.numel() else 0.0]
    assert torch.equal(out[2], torch.zeros_like(out[2]))       # empty sibling stays empty
    ret[rank] = max(errs)
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3])
def test_all_gather_merge_equals_single_process(world):
    ret = mp.Manager().dict()
    mp.spawn(_merge_worker, args=(world, _free_port(), ret), nprocs=world, join=True)
    assert len(ret) == world and max(ret.values()) < 1e-9, dict(ret)


def _bench_worker(rank, world, port, argv):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    spec = importlib.util.spec_from_file_location("bench_sharded", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(argv)


def test_bench_sharded_smoke(tmp_path):
    steps, layers, n, page, P = 2, 2, 4, 16, 200          # 13 pages -> uneven 6/7 split, last page partial
    num_pages = -(-P // page)
    g = torch.Generator().manual_seed(0)
    pages = torch.rand(steps, layers, n, num_pages, generator=g) < 0.3
    pages[:, :, 0, :6] = False                            # sibling 0 has no pages on shard 0
    pages[:, :, 0, 9] = True
    rec = {"tiny": dict(page=page, prefix_len=P, topk=32, steps=[0, 1], pages=pages)}
    sel_path, out = tmp_path / "tiny_pages.pt", tmp_path / "out.csv"
    torch.save(rec, sel_path)
    argv = ["--replay", str(sel_path), "--siblings", "2", "4", "8", "--layers", "0", "1", "--step-index", "1",
            "--q-heads", "4", "--kv-heads", "2", "--head-dim", "16", "--warmup", "1", "--iters", "3",
            "--cpu", "--out", str(out)]
    mp.spawn(_bench_worker, args=(2, _free_port(), argv), nprocs=2, join=True)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    expected = {"gpu", "world", "backend", "collective", "setting", "siblings", "layer", "shard_pages",
                "union_pages_per_shard", "selected_pages_per_shard", "imbalance", "local_ms", "local_ms_max",
                "comm_ms", "merge_ms", "total_ms", "unsharded_ms", "speedup", "max_err", "max_lse_err"}
    assert expected <= set(rows[0]), expected - set(rows[0])
    assert len(rows) == 2 * 2 * 2                         # n in {2, 4} (8 > recorded 4), 2 layers, 2 collectives
    for r in rows:
        assert r["gpu"] == "cpu" and r["world"] == "2" and r["backend"] == "gloo"
        assert r["shard_pages"] == "6/7"
        assert float(r["max_err"]) <= 2e-2 and float(r["total_ms"]) > 0
        assert sum(map(int, r["union_pages_per_shard"].split("/"))) == int(r["union_pages"])
        assert (r["fused_merge"], r["graphs"], r["select"]) == ("no", "no", "none")   # new flags off by default
        assert r["select_ms"] == ""


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_sharded", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_recording(tmp_path):
    steps, layers, n, page, P = 2, 2, 4, 16, 200          # 13 pages, last page partial
    num_pages = -(-P // page)
    g = torch.Generator().manual_seed(0)
    pages = torch.rand(steps, layers, n, num_pages, generator=g) < 0.3
    pages[:, :, 0, :6] = False
    pages[:, :, 0, 9] = True
    pages[:, :, :, 10:13] = False                         # a shard whose union is empty at world 4 (pages 10-12)
    path = tmp_path / "tiny_pages.pt"
    torch.save({"tiny": dict(page=page, prefix_len=P, topk=32, steps=[0, 1], pages=pages)}, path)
    return path


def _run_bench(tmp_path, world, extra):
    out = tmp_path / "out.csv"
    argv = ["--replay", str(_tiny_recording(tmp_path)), "--siblings", "2", "4", "--layers", "0", "1",
            "--step-index", "1", "--q-heads", "4", "--kv-heads", "2", "--head-dim", "16", "--warmup", "1",
            "--iters", "3", "--cpu", "--out", str(out), *extra]
    mp.spawn(_bench_worker, args=(world, _free_port(), argv), nprocs=world, join=True)
    with open(out) as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("world,split", [(3, "4/5/4"), (4, "3/3/4/3")])
def test_bench_sharded_world_3_4_default_method(tmp_path, world, split):
    rows = _run_bench(tmp_path, world, [])
    assert len(rows) == 2 * 2 * 2
    for r in rows:
        assert r["world"] == str(world) and r["shard_pages"] == split
        assert (r["method"], r["kv_dtype"], r["plan_ms"], r["fp8_err"]) == ("sibyl", "bf16", "", "")
        assert float(r["max_err"]) <= 2e-2
        assert len(r["total_ms_per_rank"].split("/")) == world


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "fp8_token_head"])
def test_bench_sharded_fi_union_cpu_fallback(tmp_path, kv_dtype):
    """No CUDA: sibyl_fi_union runs the same union attention (every sibling over every union page) with the
    reference kernel on the prefix stored in kv_dtype (dequantized), so the plumbing, CSV columns and checks run."""
    rows = _run_bench(tmp_path, 4, ["--method", "sibyl_fi_union", "--kv-dtype", kv_dtype, "--fused-merge",
                                    "--cuda-graphs"])
    assert len(rows) == 2 * 2 * 2
    for r in rows:
        assert (r["method"], r["kv_dtype"], r["world"], r["attn_impl"]) == ("sibyl_fi_union", kv_dtype, "4",
                                                                           "reference")
        assert r["graphs"] == "cpu-eager" and r["graph_union"] == "n/a"
        assert float(r["plan_ms"]) >= 0
        assert float(r["max_err"]) <= 2e-2
        if kv_dtype == "bf16":
            assert r["fp8_err"] == ""
        else:
            assert 0 < float(r["fp8_err"]) <= 5e-2


def test_kv_dtype_needs_fi_union():
    mod = _load_bench()
    base = ["--replay", "x.pt"]
    assert mod.parse_args(base).method == "sibyl" and mod.parse_args(base).kv_dtype == "bf16"
    with pytest.raises(SystemExit):
        mod.parse_args(base + ["--kv-dtype", "fp8"])                    # Triton union_decode is bf16 only
    a = mod.parse_args(base + ["--method", "sibyl_fi_union", "--kv-dtype", "fp8_token_head"])
    assert (a.method, a.kv_dtype) == ("sibyl_fi_union", "fp8_token_head")


def test_prepare_keeps_captured_inputs_alive(monkeypatch):
    """Regression (compact-plan graph crash): a captured graph reads the tensors fn closed over (union_decode's
    compact plan, built outside the capture) by address, so prepare() must keep fn alive as long as the replay
    callable. Before the fix the plan was freed when prepare returned, its memory was reused, and replay read
    garbage page indices -> illegal memory access."""
    import gc
    import weakref

    mod = _load_bench()
    monkeypatch.setattr(mod, "graphed", lambda fn, warmup=3: ((lambda: None), fn()))
    monkeypatch.setattr(mod.torch.cuda, "synchronize", lambda: None)

    class Plan:
        pass

    plan = Plan()
    ref = weakref.ref(plan)
    fn = (lambda p: (lambda: p and "out"))(plan)     # the output does not reference the plan
    run, status = mod.prepare(fn, True, "local")
    del fn, plan
    gc.collect()
    assert status == "yes" and ref() is not None
    del run
    gc.collect()
    assert ref() is None


def test_fp8_shard_with_whole_prefix_scales_matches_unsharded():
    """--kv-dtype fp8: each shard is quantized with the whole prefix's per-tensor scales, so its fp8 pages are
    bit-identical to the same pages of to_fp8_paged(whole prefix)."""
    from sibylkv.kv_fp8 import to_fp8_paged
    from sibylkv.paged import PagedPrefix

    mod = _load_bench()
    g = torch.Generator().manual_seed(3)
    full = PagedPrefix.from_dense(torch.randn(2, 200, 16, generator=g).bfloat16(),
                                  torch.randn(2, 200, 16, generator=g).bfloat16() * 3, 16)
    ref, ks, vs = to_fp8_paged(full)
    scales = mod.fp8_tensor_scales(full)
    assert scales == (ks, vs)
    shard = mod.shard_prefix(full, 6, 13)
    got = mod.fp8_with_scales(shard, *scales)
    assert torch.equal(got.k.view(torch.uint8), ref.k[6:13].view(torch.uint8))
    assert torch.equal(got.v.view(torch.uint8), ref.v[6:13].view(torch.uint8))
    assert got.length == shard.length == 200 - 6 * 16
