"""CUDA-only checks for scripts/bench_sharded.py --method sibyl_fi_union (FlashInfer shared-prefix kernel over each
shard's union pages) and for the --cuda-graphs --graph-union compact replay fix. Skipped without CUDA/FlashInfer;
the multi-process test also needs 2 GPUs (NCCL). CPU plumbing is covered by tests/test_sharded_bench.py."""
import csv
import importlib.util
import pathlib

import pytest
import torch
import torch.multiprocessing as mp

from sibylkv.attention import merge_many
from sibylkv.paged import PagedPrefix, union_plan
from sibylkv.sharded import shard_bounds
from test_sharded_bench import _bench_worker, _free_port

BENCH = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "bench_sharded.py"

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _has_flashinfer():
    try:
        import flashinfer  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


flashinfer = pytest.mark.skipif(not (torch.cuda.is_available() and _has_flashinfer()), reason="needs CUDA + FlashInfer")
two_gpus = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 GPUs")


def _bench():
    spec = importlib.util.spec_from_file_location("bench_sharded", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _problem(n=8, hq=28, hkv=4, d=128, P=4000, page=16, frac=0.15, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    K = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    V = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    full = PagedPrefix.from_dense(K, V, page)
    q = torch.randn(n, hq, d, device="cuda", generator=g).bfloat16()
    sel = torch.rand(n, full.num_pages, device="cuda", generator=g) < frac
    sel[:, : full.num_pages // 4] = False          # the first quarter: nobody selects -> empty shard at world 4
    sel[:, -1] = True                               # the partial last page is in the union
    return full, q, sel, 1.0 / d ** 0.5


@flashinfer
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "fp8_token_head"])
def test_sharded_fi_union_merge_equals_unsharded(world, kv_dtype):
    mod = _bench()
    full, q, sel, scale = _problem()
    n, hq = q.shape[:2]
    ts = mod.fp8_tensor_scales(full) if kv_dtype == "fp8" else None
    parts = []
    for plo, phi in shard_bounds(full.num_pages, world):
        ua = mod.UnionAttend(mod.shard_prefix(full, plo, phi), n, hq, scale, kv_dtype, True, ts)
        assert ua.plan(sel[:, plo:phi].contiguous()) >= 0
        parts.append(ua(q))
    if world == 4:
        assert torch.isneginf(parts[0][1]).all()          # nobody selected from shard 0 -> empty partial
    out, lse = merge_many(torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]))
    ua_full = mod.UnionAttend(full, n, hq, scale, kv_dtype, True, ts)
    ua_full.plan(sel)
    ref, ref_lse = ua_full(q)
    assert float((out - ref).abs().max()) <= 2e-2
    assert float((lse - ref_lse).abs().max()) <= 2e-2
    # every sibling attends to the whole union: same as union_decode(attend="union") on bf16 within 2e-2 / 5e-2
    from sibylkv.kernels.union_decode import union_decode
    u_ref = union_decode(q, full, sel, scale=scale, attend="union")[0]
    assert float((ref - u_ref).abs().max()) <= (2e-2 if kv_dtype == "bf16" else 5e-2)


@flashinfer
def test_fi_union_cuda_graph_replay():
    mod = _bench()
    full, q, sel, scale = _problem(seed=1)
    ua = mod.UnionAttend(full, q.shape[0], q.shape[1], scale, "fp8_token_head", True)
    ua.plan(sel)
    eager = ua(q)[0].clone()
    run, status = mod.prepare(lambda: ua(q), True, "fi")
    junk = [torch.full((1 << 20,), 1e9, device="cuda") for _ in range(32)]   # allocator churn
    out = run()[0]
    torch.cuda.synchronize()
    del junk
    assert status == "yes" and float((out - eager).abs().max()) <= 1e-3


@cuda
def test_compact_plan_graph_survives_allocator_reuse():
    """Regression: with --graph-union compact the plan (union page ids, hits) is built outside the capture; prepare()
    used to drop it, its memory was reused, and replay gathered garbage pages (illegal memory access on rank 1)."""
    mod = _bench()
    from sibylkv.kernels.union_decode import union_decode

    full, q, sel, scale = _problem(seed=2)
    eager = union_decode(q, full, sel, scale=scale, attend="own")[0]
    run, status = mod.prepare(
        (lambda plan: (lambda: union_decode(q, full, sel, scale=scale, attend="own", plan=plan)))(union_plan(sel)),
        True, "local")
    junk = [torch.full((1 << 16,), 2 ** 30, dtype=torch.int32, device="cuda") for _ in range(256)]
    out = run()[0]
    torch.cuda.synchronize()
    del junk
    assert status == "yes" and float((out - eager).abs().max()) <= 1e-3


def _record(tmp_path):
    steps, layers, n, page, P = 2, 2, 8, 16, 4000
    num_pages = -(-P // page)
    g = torch.Generator().manual_seed(0)
    pages = torch.rand(steps, layers, n, num_pages, generator=g) < 0.15
    pages[:, :, 0, : num_pages // 2] = False        # sibling 0 empty on shard 0
    path = tmp_path / "tiny_pages.pt"
    torch.save({"tiny": dict(page=page, prefix_len=P, topk=256, steps=[0, 1], pages=pages)}, path)
    return path


@two_gpus
@pytest.mark.parametrize("extra", [
    ["--method", "sibyl", "--cuda-graphs", "--graph-union", "compact"],             # the crash case
    ["--method", "sibyl_fi_union", "--kv-dtype", "bf16", "--cuda-graphs"],
    ["--method", "sibyl_fi_union", "--kv-dtype", "fp8_token_head", "--cuda-graphs"],
])
def test_bench_sharded_two_gpus(tmp_path, extra):
    out = tmp_path / "out.csv"
    argv = ["--replay", str(_record(tmp_path)), "--siblings", "4", "8", "--layers", "0", "1", "--step-index", "1",
            "--warmup", "2", "--iters", "5", "--fused-merge", "--select", "pages", "--out", str(out), *extra]
    mp.spawn(_bench_worker, args=(2, _free_port(), argv), nprocs=2, join=True)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * 2
    for r in rows:
        assert r["world"] == "2" and r["backend"] == "nccl" and r["graphs"] == "yes"
        assert float(r["max_err"]) <= 2e-2 and r["select_match"] == "1.0000"
        if r["method"] == "sibyl_fi_union":
            assert r["attn_impl"] == "flashinfer" and float(r["plan_ms"]) > 0
            if r["kv_dtype"] == "bf16":
                assert r["fp8_err"] == ""
            else:
                assert float(r["fp8_err"]) <= 5e-2
