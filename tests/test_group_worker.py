"""scripts/group_worker.py (Option A, Task L1): one sibling group's decode loop on its GPUs, all layers, JSON out.

CPU only here (gloo + reference attention, tiny shapes): JSON schema, step count, OOM paths (memory cap and a
simulated one-rank OOM, which must not hang the other rank), the computed memory per rank, and that world=2
gives the same attention output as world=1 on the same selections. GPU checks are skipped without CUDA."""
import importlib.util
import json
import os
import pathlib
import socket

import pytest
import torch
import torch.multiprocessing as mp

WORKER = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "group_worker.py"
GIB = 2 ** 30

SCHEMA = {"name", "prefix_len", "siblings", "union_factor", "kv_dtype", "world", "steps", "layers", "step_ms",
          "mean_ms", "p50_ms", "p95_ms", "comm_ms_mean", "peak_gib", "setup_s", "wall_s", "start_ts", "end_ts",
          "host", "gpus", "ok", "error"}


def _load():
    spec = importlib.util.spec_from_file_location("group_worker", WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _argv(out, *extra, kv="bf16", steps=4, layers=3):
    # 1000 tokens / page 16 -> 63 pages (last one partial), budget round(63 * 0.125) = 8 pages per sibling
    return ["--name", "g0", "--prefix-len", "1000", "--page", "16", "--siblings", "4", "--union-factor", "2",
            "--kv-dtype", kv, "--steps", str(steps), "--warmup", "1", "--layers", str(layers),
            "--budget-frac", "0.125", "--reserve-gib", "0.0001", "--seed", "3", "--q-heads", "4", "--kv-heads", "2",
            "--head-dim", "16", "--index-heads", "2", "--index-dim", "8", "--cpu", "--out", str(out), *extra]


def _worker(rank, world, port, argv, codes):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank))
    codes[rank] = _load().main(argv)


def _spawn(world, argv):
    codes = mp.Manager().dict()
    mp.spawn(_worker, args=(world, _free_port(), argv, codes), nprocs=world, join=True)
    return dict(codes)


@pytest.fixture(autouse=True)
def _no_torchrun_env(monkeypatch):
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(k, raising=False)


def test_union_factor_accepts_levels_and_numbers():
    mod = _load()
    a = mod.parse_args(["--name", "x", "--prefix-len", "65536", "--siblings", "8", "--union-factor", "low",
                        "--out", "o.json"])
    assert (a.overlap_mode, a.union_factor) == ("low", 3.5)
    assert (a.layers, a.page, a.budget_frac, a.kv_dtype, a.reserve_gib) == (28, 64, 0.03125, "bf16", 14.2)
    assert a.cuda_graphs and a.fused_merge
    a = mod.parse_args(["--name", "x", "--prefix-len", "65536", "--siblings", "8", "--union-factor", "1.7",
                        "--out", "o.json", "--no-cuda-graphs", "--no-fused-merge"])
    assert (a.overlap_mode, a.union_factor, a.cuda_graphs, a.fused_merge) == ("uf1.7", 1.7, False, False)
    with pytest.raises(SystemExit):
        mod.parse_args(["--name", "x", "--prefix-len", "8", "--siblings", "2", "--union-factor", "1",
                        "--kv-dtype", "int4", "--out", "o.json"])


def test_resident_bytes_qwen_shapes():
    mod = _load()
    kw = dict(page=64, layers=28, hkv=4, head_dim=128, index_dim=64)
    # 256K tokens, bf16, one GPU: K+V = 28 * 2 * 262144 * 4 * 128 * 2 B = 14 GiB; indexer keys 28 * 262144 * 64 * 2
    b = mod.resident_bytes(262144, world=1, rank=0, kv_dtype="bf16", **kw)
    assert b["kv"] == 14 * GIB and b["index"] == 28 * 262144 * 64 * 2 and b["scales"] == 0
    f = mod.resident_bytes(262144, world=1, rank=0, kv_dtype="fp8_token_head", **kw)
    assert f["kv"] == 7 * GIB and f["scales"] == 28 * 2 * 262144 * 4 * 4
    halves = [mod.resident_bytes(262144, world=2, rank=r, kv_dtype="bf16", **kw)["kv"] for r in range(2)]
    assert halves == [7 * GIB, 7 * GIB]
    # uneven page split: the shards' bytes add up to the whole prefix (63 pages over 2 ranks)
    small = dict(page=16, layers=3, hkv=2, head_dim=16, index_dim=8)
    tot = [mod.resident_bytes(1000, world=2, rank=r, kv_dtype="bf16", **small) for r in range(2)]
    whole = mod.resident_bytes(1000, world=1, rank=0, kv_dtype="bf16", **small)
    assert sum(t["kv"] for t in tot) == whole["kv"] and sum(t["index"] for t in tot) == whole["index"]


def test_world1_json_schema_and_steps(tmp_path):
    mod = _load()
    out = tmp_path / "g0.json"
    assert mod.main(_argv(out, steps=5)) == 0
    r = json.loads(out.read_text())
    assert SCHEMA <= set(r), SCHEMA - set(r)
    assert r["ok"] is True and r["error"] is None
    assert (r["name"], r["prefix_len"], r["siblings"], r["union_factor"], r["kv_dtype"]) == ("g0", 1000, 4, 2.0, "bf16")
    assert (r["world"], r["steps"], r["layers"]) == (1, 5, 3)
    assert len(r["step_ms"]) == 5 and all(t > 0 for t in r["step_ms"])
    assert r["p50_ms"] <= r["p95_ms"] and min(r["step_ms"]) <= r["mean_ms"] <= max(r["step_ms"])
    assert r["comm_ms_mean"] == 0.0
    assert r["end_ts"] >= r["start_ts"] and r["wall_s"] >= r["setup_s"] >= 0
    assert abs(r["union_factor_achieved"] - 2.0) <= 0.1
    # CPU: peak is the resident storage this rank allocated (KV + indexer keys + reserve)
    small = dict(page=16, layers=3, hkv=2, head_dim=16, index_dim=8)
    exp = sum(mod.resident_bytes(1000, world=1, rank=0, kv_dtype="bf16", **small).values()) + int(0.0001 * GIB)
    assert r["peak_gib"] == pytest.approx(exp / GIB, abs=1e-6)
    assert r["graphs"] == "cpu-eager"


@pytest.mark.parametrize("kv", ["bf16", "fp8_token_head"])
def test_world2_equals_world1(tmp_path, kv):
    mod = _load()
    d1, d2 = tmp_path / "w1.pt", tmp_path / "w2.pt"
    assert mod.main(_argv(tmp_path / "w1.json", "--dump-out", str(d1), kv=kv)) == 0
    codes = _spawn(2, _argv(tmp_path / "w2.json", "--dump-out", str(d2), kv=kv))
    assert codes == {0: 0, 1: 0}
    r = json.loads((tmp_path / "w2.json").read_text())
    assert SCHEMA <= set(r) and r["ok"] is True and r["world"] == 2
    assert len(r["step_ms"]) == 4 and r["comm_ms_mean"] > 0
    a, b = torch.load(d1), torch.load(d2)
    assert len(a) == len(b) == 3                                   # one (out, lse) per layer
    for (o1, l1), (o2, l2) in zip(a, b):
        assert torch.isfinite(l1).all()
        assert torch.allclose(o1, o2, atol=1e-5, rtol=0), float((o1 - o2).abs().max())
        assert torch.allclose(l1, l2, atol=1e-5, rtol=0), float((l1 - l2).abs().max())


def test_mem_cap_oom_reports_not_fit(tmp_path):
    mod = _load()
    out = tmp_path / "oom.json"
    # KV alone is 3 layers * 2 * 1008 * 2 * 16 * 2 B ~ 0.38 MiB > the 0.1 MiB cap
    assert mod.main(_argv(out, "--mem-cap-gib", str(0.1 / 1024))) == 0
    r = json.loads(out.read_text())
    assert SCHEMA <= set(r)
    assert r["ok"] is False and r["oom"] is True and "out of memory" in r["error"].lower()
    assert r["step_ms"] == [] and r["mean_ms"] is None and r["steps"] == 4


def test_reserve_that_does_not_fit_ooms(tmp_path):
    mod = _load()
    out = tmp_path / "oom.json"
    # KV fits under the 1 MiB cap, the 2 MiB "weights" do not
    assert mod.main(_argv(out, "--mem-cap-gib", str(1 / 1024), "--reserve-gib", str(2 / 1024))) == 0
    r = json.loads(out.read_text())
    assert r["ok"] is False and r["oom"] is True and "reserve" in r["error"]


def test_one_rank_oom_world2_does_not_hang(tmp_path):
    out = tmp_path / "oom2.json"
    codes = _spawn(2, _argv(out, "--simulate-oom-rank", "1"))
    assert codes == {0: 0, 1: 0}
    r = json.loads(out.read_text())
    assert r["ok"] is False and r["oom"] is True and r["world"] == 2
    assert "rank 1" in r["error"] and r["step_ms"] == []


def test_bad_request_is_an_error_not_oom(tmp_path):
    mod = _load()
    out = tmp_path / "bad.json"
    assert mod.main(_argv(out, "--budget-frac", "2.0")) == 1         # budget > num_pages -> ValueError, exit 1
    r = json.loads(out.read_text())
    assert r["ok"] is False and r["oom"] is False and r["error"]


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _has_flashinfer():
    try:
        import flashinfer  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not (torch.cuda.is_available() and _has_flashinfer()), reason="needs CUDA + FlashInfer")
@pytest.mark.parametrize("kv", ["bf16", "fp8_token_head"])
def test_gpu_graphs_equal_eager_and_shared_workspace(tmp_path, kv):
    """GPU, world 1, Qwen head shapes: CUDA-graph replay (one shared FlashInfer workspace for every layer) gives the
    eager output; the resident KV is stored only in kv_dtype (no bf16 copy kept for fp8)."""
    mod = _load()
    base = ["--name", "g", "--prefix-len", "8192", "--siblings", "8", "--union-factor", "mid", "--kv-dtype", kv,
            "--steps", "3", "--warmup", "1", "--layers", "4", "--reserve-gib", "0.01"]
    outs = {}
    for tag, extra in (("eager", ["--no-cuda-graphs"]), ("graphs", [])):
        dump = tmp_path / f"{tag}.pt"
        assert mod.main(base + ["--out", str(tmp_path / f"{tag}.json"), "--dump-out", str(dump), *extra]) == 0
        r = json.loads((tmp_path / f"{tag}.json").read_text())
        assert r["ok"] and len(r["step_ms"]) == 3
        outs[tag] = torch.load(dump)
    assert r["graphs"] == "yes"
    for (o1, l1), (o2, l2) in zip(outs["eager"], outs["graphs"]):
        assert float((o1 - o2).abs().max()) <= 1e-3 and float((l1 - l2).abs().max()) <= 1e-3
    res = sum(mod.resident_bytes(8192, world=1, rank=0, kv_dtype=kv, page=64, layers=4, hkv=4, head_dim=128,
                                 index_dim=64).values())
    # steady peak: resident + reserve + one workspace + per-layer FlashInfer int buffers, well under a bf16 copy
    assert r["peak_gib"] * GIB < res + 0.01 * GIB + 256 * 2 ** 20 + 4 * 16 * 2 ** 20 + 64 * 2 ** 20
    # what the rank holds after construction: storages within 10% of the accounting; torch-allocated = that plus
    # the shared 256 MiB workspace and FlashInfer's 8 MiB int buffer per layer (+ small plan/merge buffers)
    assert abs(r["resident_measured_gib"] * GIB - res) <= 0.10 * res
    bufs = 256 * 2 ** 20 + 4 * 8 * 2 ** 20
    assert abs(r["allocated_before_reserve_gib"] * GIB - (res + bufs)) <= 0.10 * (res + bufs)


def test_shard_prefix_owns_only_its_pages():
    """Regression (Nexus job 8680455): a dim-0 slice of a contiguous tensor is already contiguous, so
    .contiguous() returned a VIEW and every rank kept the whole layer's storage alive (2x memory at d=2)."""
    spec = importlib.util.spec_from_file_location("bench_sharded", WORKER.parent / "bench_sharded.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    from sibylkv.paged import PagedPrefix
    full = PagedPrefix(torch.randn(10, 4, 2, 8).bfloat16(), torch.randn(10, 4, 2, 8).bfloat16(), 4, 38)
    for lo, hi in ((0, 5), (5, 10)):
        sh = bs.shard_prefix(full, lo, hi)
        for t, ref in ((sh.k, full.k), (sh.v, full.v)):
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
            assert t.untyped_storage().data_ptr() != ref.untyped_storage().data_ptr()
            assert torch.equal(t, ref[lo:hi])


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("kv", ["bf16", "fp8_token_head"])
def test_resident_memory_matches_accounting(tmp_path, world, kv):
    """The storage a rank actually holds after construction (CPU: unique storages of its shard KV, scales and
    indexer keys; GPU: torch.cuda.memory_allocated before the reserve) is within 10% of resident_bytes()
    (+ FlashInfer buffers on GPU), i.e. a rank holds only its shard."""
    mod = _load()
    out = tmp_path / "r.json"
    argv = _argv(out, kv=kv)
    if world == 1:
        assert mod.main(argv) == 0
    else:
        assert _spawn(2, argv) == {0: 0, 1: 0}
    r = json.loads(out.read_text())
    assert r["ok"]
    small = dict(page=16, layers=3, hkv=2, head_dim=16, index_dim=8)
    exp = max(sum(mod.resident_bytes(1000, world=world, rank=k, kv_dtype=kv, **small).values())
              for k in range(world)) / GIB
    assert r["resident_expected_gib"] == pytest.approx(exp, abs=1e-6)
    assert abs(r["resident_measured_gib"] - exp) <= 0.10 * exp, (r["resident_measured_gib"], exp)
