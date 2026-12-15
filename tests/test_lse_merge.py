"""Fused log-sum-exp merge (sibylkv.kernels.lse_merge) vs sibylkv.attention.merge_many, and the bench's
--fused-merge / --cuda-graphs / --select pages flags on CPU (gloo), where they fall back to the eager PyTorch path."""
import csv

import pytest
import torch
import torch.multiprocessing as mp

from sibylkv.attention import merge_many
from sibylkv.sharded import merge_partials
from test_sharded_bench import _bench_worker, _free_port

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")


def _partials(w, n, hq, d, device="cpu", dtype=torch.float32, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    outs = torch.randn(w, n, hq, d, device=device, generator=g).to(dtype)
    lses = (torch.randn(w, n, hq, device=device, generator=g) * 4).float()
    lses[0, 0] = float("-inf")                    # sibling 0: shard 0 holds none of its pages
    if n > 1:
        lses[:, 1, :2] = float("-inf")            # sibling 1, heads 0-1: empty on every shard
    lses[w - 1, 2:, 3] = float("-inf")            # last shard empty for one head of the rest
    return outs, lses


def _check(got, ref):
    out, lse = got
    rout, rlse = ref
    assert out.dtype == torch.float32 and out.shape == rout.shape and lse.shape == rlse.shape
    assert torch.equal(torch.isneginf(lse), torch.isneginf(rlse))
    fin = torch.isfinite(rlse)
    assert float((lse[fin] - rlse[fin]).abs().max()) < 1e-4
    assert float((out - rout).abs().max()) < 2e-2
    assert not out.isnan().any()


@cuda
@pytest.mark.parametrize("w", [2, 3, 4])
@pytest.mark.parametrize("n,hq,d", [(1, 4, 64), (8, 28, 128), (33, 28, 128)])
def test_fused_matches_merge_many(w, n, hq, d):
    from sibylkv.kernels.lse_merge import fused_lse_merge
    outs, lses = _partials(w, n, hq, d, device="cuda")
    out, lse = fused_lse_merge(outs, lses)
    _check((out, lse), merge_many(outs, lses))
    if n > 1:                                                       # sibling 1 exists: all -inf -> out 0, lse -inf
        assert torch.equal(out[1, :2], torch.zeros_like(out[1, :2]))
        assert torch.isneginf(lse[1, :2]).all()


@cuda
@pytest.mark.parametrize("w", [2, 3, 4])
def test_fused_bf16_inputs(w):
    from sibylkv.kernels.lse_merge import fused_lse_merge
    outs, lses = _partials(w, 8, 28, 128, device="cuda", dtype=torch.bfloat16)
    _check(fused_lse_merge(outs, lses), merge_many(outs, lses))


@cuda
@pytest.mark.parametrize("w", [2, 3, 4])
def test_fused_reads_packed_gather_buffer(w):
    """The bench merges views of the packed all-gather buffer [W, n, Hq, D+1] without copying them."""
    from sibylkv.kernels.lse_merge import fused_lse_merge
    outs, lses = _partials(w, 8, 28, 128, device="cuda")
    buf = torch.cat([outs, lses.unsqueeze(-1)], dim=-1)
    _check(fused_lse_merge(buf[..., :-1], buf[..., -1]), merge_many(outs, lses))


@cuda
def test_fused_all_empty():
    from sibylkv.kernels.lse_merge import fused_lse_merge
    outs = torch.randn(3, 4, 8, 64, device="cuda")
    lses = torch.full((3, 4, 8), float("-inf"), device="cuda")
    out, lse = fused_lse_merge(outs, lses)
    assert torch.equal(out, torch.zeros_like(out)) and torch.isneginf(lse).all()


@cuda
def test_merge_partials_fused_on_cuda():
    outs, lses = _partials(2, 8, 28, 128, device="cuda")
    _check(merge_partials(outs, lses, fused=True), merge_many(outs, lses))


@cuda
def test_fused_merge_cuda_graph():
    from sibylkv.kernels.lse_merge import fused_lse_merge
    outs, lses = _partials(3, 8, 28, 128, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused_lse_merge(outs, lses)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static = fused_lse_merge(outs, lses)
    new_outs, new_lses = _partials(3, 8, 28, 128, device="cuda", seed=1)
    outs.copy_(new_outs)
    lses.copy_(new_lses)
    graph.replay()
    _check(static, merge_many(new_outs, new_lses))


@pytest.mark.parametrize("w", [2, 3, 4])
def test_merge_partials_cpu_falls_back_to_merge_many(w):
    outs, lses = _partials(w, 5, 8, 16)
    out, lse = merge_partials(outs, lses, fused=True)
    rout, rlse = merge_many(outs, lses)
    assert torch.equal(out, rout) and torch.equal(lse, rlse)


def _record(tmp_path):
    steps, layers, n, page, P = 2, 2, 4, 16, 200          # 13 pages -> 6/7 split
    num_pages = -(-P // page)
    g = torch.Generator().manual_seed(0)
    pages = torch.rand(steps, layers, n, num_pages, generator=g) < 0.3
    pages[:, :, 0, :6] = False                            # sibling 0 has no pages on shard 0 (lse -inf there)
    pages[:, :, 0, 9] = True
    path = tmp_path / "tiny_pages.pt"
    torch.save({"tiny": dict(page=page, prefix_len=P, topk=32, steps=[0, 1], pages=pages)}, path)
    return path


def _run_bench(tmp_path, extra):
    out = tmp_path / "out.csv"
    argv = ["--replay", str(_record(tmp_path)), "--siblings", "2", "4", "--layers", "0", "1", "--step-index", "1",
            "--q-heads", "4", "--kv-heads", "2", "--head-dim", "16", "--index-heads", "4", "--index-dim", "16",
            "--warmup", "1", "--iters", "3", "--cpu", "--out", str(out), *extra]
    mp.spawn(_bench_worker, args=(2, _free_port(), argv), nprocs=2, join=True)
    with open(out) as f:
        return list(csv.DictReader(f))


def test_bench_fused_merge_graphs_select_on_cpu(tmp_path):
    rows = _run_bench(tmp_path, ["--fused-merge", "--cuda-graphs", "--select", "pages"])
    assert len(rows) == 2 * 2 * 2                         # n in {2, 4}, 2 layers, 2 collectives
    for r in rows:
        assert r["backend"] == "gloo" and float(r["max_err"]) <= 2e-2
        assert r["graphs"] == "cpu-eager"                 # no CUDA: requested graphs run eagerly
        assert r["select"] == "pages"
        assert r["fused_merge"] == ("cpu-fallback" if r["collective"] == "allgather" else "n/a")
        assert float(r["select_ms"]) > 0 and float(r["unsharded_select_ms"]) > 0
        assert float(r["select_comm_ms"]) >= 0
        assert r["select_match"] == "1.0000"              # sharded page top-k == unsharded page top-k

