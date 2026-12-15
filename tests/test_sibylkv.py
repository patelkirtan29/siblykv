"""Correctness of every SibylKV piece.  Run:  python -m pytest -q tests"""
import csv
import math
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sibylkv import (
    LLAMA_31_8B, AlwaysOneGPU, AlwaysSplit, ClusterSpec, GroupFeatures, Scheduler, UniformQuant,
    decode_step, fake_quant, implied_overlap, indexer_scores, indexer_scores_per_request,
    masked_attention, merge_many, merge_partial, pairwise_jaccard, per_request_sparse, select_topk,
    selection_mask, shard_bounds, shard_partials, sharded_decode, sharded_decode_simulated,
    union_factor_observed, union_gather_sparse,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
N, HQ, HKV, D, L, S = 6, 8, 2, 32, 1000, 7    # siblings, heads, dims, prefix, suffix
HI, DI, TOPK, B = 4, 16, 96, 16               # indexer heads/dim, top-k, block size


def group(device="cpu", dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype).to(device)
    return dict(q=r(N, HQ, D), k=r(HKV, L, D), v=r(HKV, L, D), ks=r(N, HKV, S, D), vs=r(N, HKV, S, D),
                qi=r(N, HI, DI), w=r(N, HI).abs(), ki=r(L, DI))


def dense_reference(q, k, v, ks, vs):
    """Per sibling: plain softmax attention over [prefix ; own suffix]."""
    outs = []
    for i in range(q.shape[0]):
        kk = torch.cat([k, ks[i]], 1).repeat_interleave(HQ // HKV, 0)
        vv = torch.cat([v, vs[i]], 1).repeat_interleave(HQ // HKV, 0)
        p = torch.softmax(torch.einsum("hd,htd->ht", q[i], kk) / math.sqrt(D), -1)
        outs.append(torch.einsum("ht,htd->hd", p, vv))
    return torch.stack(outs)


def test_merge_with_empty_partial():
    g = group()
    o, l = masked_attention(g["q"], g["k"], g["v"])
    empty = torch.zeros_like(o), torch.full_like(l, float("-inf"))
    out, lse = merge_partial(o, l, *empty)
    assert torch.equal(out, o) and torch.equal(lse, l)


def test_batched_indexer_matches_per_request():
    g = group()
    a = indexer_scores(g["qi"], g["w"], g["ki"])
    b = indexer_scores_per_request(g["qi"], g["w"], g["ki"])
    torch.testing.assert_close(a, b)
    assert torch.equal(select_topk(a, TOPK), select_topk(b, TOPK))


@pytest.mark.parametrize("device", DEVICES)
def test_dense_modes_match_reference(device):
    g = group(device, torch.float32)
    ref = dense_reference(*(g[x] for x in ("q", "k", "v", "ks", "vs")))
    for mode in ("hydragen", "per_request_dense"):
        out, _ = decode_step(mode, g["q"], g["k"], g["v"], g["ks"], g["vs"])
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_union_gather_equals_per_request_sparse(device):
    g = group(device)
    mask = selection_mask(select_topk(indexer_scores(g["qi"], g["w"], g["ki"]), TOPK), L)
    o1, l1, s1 = per_request_sparse(g["q"], g["k"], g["v"], mask, B)
    o2, l2, s2 = union_gather_sparse(g["q"], g["k"], g["v"], mask, B)
    torch.testing.assert_close(o1, o2)
    torch.testing.assert_close(l1, l2)
    assert s2["blocks_fetched"] <= s1["blocks_fetched"]


def test_sparse_with_full_selection_is_dense():
    g = group()
    for mode in ("sibyl", "per_request_sparse"):
        out, _ = decode_step(mode, g["q"], g["k"], g["v"], g["ks"], g["vs"], g["qi"], g["w"], g["ki"],
                             topk=L, block_size=B)
        torch.testing.assert_close(out, dense_reference(*(g[x] for x in ("q", "k", "v", "ks", "vs"))))


def test_sibyl_mode_equals_per_request_sparse_mode():
    g = group()
    kw = dict(topk=TOPK, block_size=B)
    a, sa = decode_step("sibyl", **{x: g[x] for x in g}, **kw)
    b, sb = decode_step("per_request_sparse", **{x: g[x] for x in g}, **kw)
    torch.testing.assert_close(a, b)
    assert sa["indexer_scans"] == 1 and sb["indexer_scans"] == N


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_sharded_simulated_equals_single_gpu(d):
    g = group()
    mask = selection_mask(select_topk(indexer_scores(g["qi"], g["w"], g["ki"]), TOPK), L)
    ref, ref_lse, _ = union_gather_sparse(g["q"], g["k"], g["v"], mask, B)
    out, lse, _ = sharded_decode_simulated(g["q"], g["k"], g["v"], g["qi"], g["w"], g["ki"], TOPK, d, B)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(lse, ref_lse)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _dist_worker(rank, world, port, ret):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    g = group()
    mask = selection_mask(select_topk(indexer_scores(g["qi"], g["w"], g["ki"]), TOPK), L)
    ref, ref_lse, _ = union_gather_sparse(g["q"], g["k"], g["v"], mask, B)
    lo, hi = round(rank * L / world), round((rank + 1) * L / world)
    out, lse, sl = sharded_decode(g["q"], g["k"][:, lo:hi], g["v"][:, lo:hi], g["qi"], g["w"],
                                  g["ki"][lo:hi], lo, TOPK, B)
    err = lambda a, b: float((a - b).abs().max()) if a.numel() else 0.0
    ret[rank] = max(err(out, ref[sl]), err(lse, ref_lse[sl]))
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_sharded_distributed_gloo(world):
    """Real multi-process shards (gloo on CPU) with the LSE reduce-scatter."""
    ret = mp.Manager().dict()
    mp.spawn(_dist_worker, args=(world, _free_port(), ret), nprocs=world, join=True)
    assert max(ret.values()) < 1e-9, dict(ret)


def test_quant_error_ordering():
    x = torch.randn(4, 64, 128)
    err = {p: float((fake_quant(x, p) - x).norm() / x.norm()) for p in ("bf16", "fp8", "int4")}
    assert err["bf16"] < err["fp8"] < err["int4"] < 0.2, err


def test_overlap_metrics():
    same = torch.zeros(4, 100, dtype=torch.bool)
    same[:, :10] = True
    assert pairwise_jaccard(same) == 1.0 and union_factor_observed(same) == 1.0
    disjoint = torch.zeros(4, 100, dtype=torch.bool)
    for i in range(4):
        disjoint[i, i * 10 : (i + 1) * 10] = True
    assert pairwise_jaccard(disjoint) == 0.0 and union_factor_observed(disjoint) == 4.0
    assert abs(implied_overlap(disjoint)) < 1e-9


def test_scheduler_reproduces_doc_worked_example():
    """Doc: 8 siblings, 1M-token report, KV ~137 GB BF16; INT4 fails the accuracy
    budget, FP8 passes -> 2 GPUs at FP8."""
    assert abs(LLAMA_31_8B.kv_bytes_per_token() - 128 * 1024) < 1
    g = GroupFeatures(n_siblings=8, prefix_len=2**20, overlap=0.7,
                      accuracy_drop={"bf16": 0.0, "fp8": 0.3, "int4": 4.0}, accuracy_budget=1.0)
    dec = Scheduler(cluster=ClusterSpec(num_gpus=4, gpu_mem_bytes=80e9)).decide(g)
    assert (dec.shards, dec.precision) == (2, "fp8"), dec


def test_scheduler_short_context_and_baselines():
    c = ClusterSpec(num_gpus=4)
    short = GroupFeatures(n_siblings=8, prefix_len=64 * 1024)
    assert (Scheduler(cluster=c).decide(short).shards, Scheduler(cluster=c).decide(short).precision) == (1, "bf16")
    assert AlwaysOneGPU(cluster=c).decide(short).shards == 1
    assert AlwaysSplit(cluster=c).decide(short).shards == 4
    assert UniformQuant("int4", cluster=c).decide(short).precision == "int4"
    s = Scheduler(cluster=c)
    cur = s.decide(short)
    assert not s.should_move(short, cur, cur, 10_000)


@pytest.mark.parametrize("d", [1, 2, 3, 8])
@pytest.mark.parametrize("block", [1, 16])
def test_shard_partials_merge_to_union_gather(d, block):
    """Real selections are uneven: here every pick sits in the first quarter, so most shards are empty."""
    g = group()
    scores = indexer_scores(g["qi"], g["w"], g["ki"])
    scores[:, L // 4:] -= 1e6
    mask = selection_mask(select_topk(scores, TOPK), L)
    ref, ref_lse, st = union_gather_sparse(g["q"], g["k"], g["v"], mask, block)
    parts = shard_partials(g["q"], g["k"], g["v"], mask, d, block)
    out, lse = merge_many(torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]))
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(lse, ref_lse)
    assert [p[3] for p in parts] == shard_bounds(L, d, block)
    assert all(lo % block == 0 for (lo, _) in (p[3] for p in parts))
    # block-aligned shards load exactly the unsharded union (token-level: the union of selected tokens)
    assert sum(p[2]["tokens_gathered"] for p in parts) == st["tokens_gathered"]
    if block == 1:
        assert st["tokens_gathered"] == int(mask.any(0).sum())
    if d == 8:
        assert sum(p[2]["tokens_gathered"] == 0 for p in parts) >= 5


# ---------------------------------------------------------------- measure_overlap.py core (tiny random model, CPU)
def _measure_module():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "measure_overlap.py"
    spec = importlib.util.spec_from_file_location("measure_overlap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_distinct_prefix_counts():
    mo = _measure_module()
    assert mo.distinct_prefix_counts([[1, 2, 3], [1, 2, 4], [1, 5, 3], [1, 2, 3]]) == [1, 2, 3]


def test_eos_ids_include_generation_config():
    mo = _measure_module()

    class Tok:
        eos_token_id = 7
        convert_tokens_to_ids = staticmethod(lambda t: None)

    class Model:
        class generation_config:
            eos_token_id = [7, 9, 11]

    assert mo.eos_ids(Tok(), Model()) == [7, 9, 11]


@pytest.mark.parametrize("workload", ["best_of_n", "many_questions"])
def test_sibling_batches_give_the_same_measurement(workload):
    """Decoding 6 siblings in batches of 4 + 2 must give exactly the rows of one batch of 6 when sampling is
    deterministic (near-zero temperature): batching only changes memory, not what is measured."""
    transformers = pytest.importorskip("transformers")
    import copy
    from sibylkv_exp.workloads import build_suffix_batch

    mo = _measure_module()
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg._attn_implementation = "eager"
    model = transformers.LlamaForCausalLM(cfg).eval()
    n, P, steps, topk = 6, 80, 5, 8
    ids = torch.randint(0, 97, (1, P))
    suffix = None
    if workload == "many_questions":
        suffix = build_suffix_batch([torch.randint(0, 97, (1 + i % 3,)).tolist() for i in range(n)], 0, P)
    cache = transformers.DynamicCache()
    with torch.no_grad():
        first = model(input_ids=ids, past_key_values=cache, use_cache=True).logits[:, -1]
    edge = torch.zeros(P, dtype=torch.bool)
    edge[:4] = edge[-4:] = True
    sample = lambda logits: logits.float().argmax(-1, keepdim=True)

    def run(batch):
        recs = []
        for lo in range(0, n, batch):
            c = copy.deepcopy(cache)
            sibs = range(lo, min(lo + batch, n))
            c.batch_repeat_interleave(len(sibs))
            recs.append(mo.decode_siblings(model, c, P, sibs, steps, sample, topk, edge,
                                           None if suffix else first, suffix, log=lambda *_: None))
        return mo.overlap_rows(recs, P, 16, edge)

    rows_one, idx_one = run(n)
    rows_two, idx_two = run(4)
    assert rows_one == rows_two and len(rows_one) == steps * 2
    assert all(torch.equal(a, b) for a, b in zip(idx_one, idx_two)) and idx_one[0].shape == (2, n, topk)
    r = rows_one[-1]
    assert 1 <= r["union_factor_blk"] <= n and 0 <= r["edge_mass"] <= 1 and 0 < r["prefix_mass_in_topk"] <= 1


def test_bench_replay_shards_and_indexer_end_to_end_on_cpu(tmp_path, monkeypatch):
    """scripts/bench_decode.py's replay, shard replay and indexer benchmark on one fake saved selection, then
    the analysis: every output row is consistent and the exactness checks pass. (Timings on CPU mean nothing.)"""
    import importlib.util
    import pathlib
    from sibylkv_exp import bench_analysis

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_decode.py"
    spec = importlib.util.spec_from_file_location("bench_decode", path)
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    monkeypatch.setattr(bd, "DEVICE", "cpu")
    n, P, k, layers = 4, 512, 32, 2
    data = tmp_path / "s" / "data"
    data.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    idx = torch.stack([torch.stack([torch.randperm(P // 2, generator=g)[:k].sort().values.repeat(n, 1)
                                    + (torch.arange(n)[:, None] * 3 if l else 0) for l in range(layers)])
                       for _ in range(2)]).to(torch.int32)            # [S=2, layers, n, k]; picks in the first half
    torch.save(dict(prefix_tokens=P, topk=k, block_size=16, siblings=n, workload="best_of_n", doc=None, seed=0,
                    model="m", steps=[0, 7], idx=idx), data / "overlap_r_selections.pt")
    dims = (8, 2, 16, 4, 8)
    bench = tmp_path / "s" / "bench"
    bd.replay(str(tmp_path / "s"), [1, 16], 1, str(bench / "replay.csv"), dims)
    bd.replay_shards(str(tmp_path / "s"), [2, 4], [1, 16], 1, str(bench / "shards.csv"), dims)
    bd.indexer_bench([256, 512], [1, 4], 1, str(bench / "indexer.csv"), 4, 8)
    rows = list(csv.DictReader(open(bench / "shards.csv")))
    assert len(rows) == 2 * layers * 2 * 2
    assert all(int(r["tokens_total"]) == int(r["tokens_unsharded"]) for r in rows)
    assert any(int(r["tokens_max"]) == int(r["tokens_unsharded"]) for r in rows if r["shards"] == "2")  # all in shard 0
    res = bench_analysis.analyze(tmp_path, "s", log=lambda *_: None)
    assert res["errors"] == 0 and res["out_diff"] < 1e-3
    assert len(res["indexer"]) == 4 and all(r["max_abs_diff"] == "" or float(r["max_abs_diff"]) < 1
                                           for r in csv.DictReader(open(bench / "indexer.csv")))
    bd.replay_shards(str(tmp_path / "s"), [2, 4], [1, 16], 1, str(bench / "shards.csv"), dims)  # resumes: no new rows
    assert len(list(csv.DictReader(open(bench / "shards.csv")))) == len(rows)


def test_shard_bounds_cover_and_align():
    for length, d, align in [(16413, 8, 64), (1000, 3, 16), (64, 4, 64), (10, 4, 1)]:
        b = shard_bounds(length, d, align)
        assert len(b) == d and b[0][0] == 0 and b[-1][1] == length
        assert all(hi == lo2 for (_, hi), (lo2, _) in zip(b, b[1:])) and all(lo <= hi for lo, hi in b)
        assert all(lo % align == 0 for lo, _ in b)
    assert shard_bounds(1000, 4) == [(0, 250), (250, 500), (500, 750), (750, 1000)]  # old default unchanged
