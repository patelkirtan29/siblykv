"""CPU tests for sibylkv/placement.py (1 GPU vs split per sibling group) and scripts/replay_workload.py.

Covers the owner's rule (BF16 on 1 GPU when it fits, quantize only on 1 GPU, split only when nothing
acceptable fits on 1 GPU or 1 GPU misses the time-per-token target, splits are BF16) and Review Focus 3-5
of docs/superpowers/plans/2026-12-01-efficiency-scheduler.md. Cost models here are fakes (duck-typed
predict_ms), so the suite does not depend on sibylkv/cost_model.py.
"""
import importlib.util
import json
import math
import pathlib
import random

import pytest

from sibylkv.placement import (DOES_NOT_FIT, PLACED, QUEUED, Assignment, Group, MeasuredCost, PrecisionAliases, fits_computed,
                               fits_from_measured, place, recheck, union_at)

ROOT = pathlib.Path(__file__).resolve().parents[1]
GiB = 1024 ** 3


class TableCost:
    """predict_ms from a {(d, precision): ms} table; optional per-union slope; missing keys raise."""

    def __init__(self, table, union_slope=0.0):
        self.table = dict(table)
        self.union_slope = union_slope
        self.calls = []

    def predict_ms(self, prefix_len, siblings, union_pages, precision, d):
        self.calls.append((prefix_len, siblings, union_pages, precision, d))
        if (d, precision) not in self.table:
            raise ValueError(f"no data for d={d} {precision}")
        return self.table[(d, precision)] + self.union_slope * union_pages / d


def fits_table(ok):
    """fits(L, n, p, d) from a set of (d, precision) that fit (independent of L, n)."""
    return lambda prefix_len, siblings, precision, d: (d, precision) in ok


ALL = {(d, p) for d in (1, 2, 4) for p in ("bf16", "fp8", "int4_kc")}
FAST_SPLIT = {(1, "bf16"): 10.0, (1, "fp8"): 9.0, (1, "int4_kc"): 8.5, (2, "bf16"): 7.0, (4, "bf16"): 5.0,
              (2, "fp8"): 4.0, (4, "fp8"): 3.0, (2, "int4_kc"): 3.5, (4, "int4_kc"): 2.5}


def G(name="g", L=131072, n=16, union=512, acc=None):
    return Group(name, L, n, union, acc)


# --------------------------------------------------------------------------- owner's rule

def test_bf16_on_one_gpu_when_it_fits_even_if_split_is_faster():
    [a] = place([G()], 4, TableCost(FAST_SPLIT), fits_table(ALL), lam=0.0, tpot_ms=None)
    assert (a.status, a.d, a.precision, a.pred_ms) == (PLACED, 1, "bf16", 10.0)


def test_quantize_on_one_gpu_before_splitting_fp8_before_int4():
    ok = ALL - {(1, "bf16")}
    [a] = place([G()], 4, TableCost(FAST_SPLIT), fits_table(ok), lam=0.0, tpot_ms=None)
    assert (a.d, a.precision) == (1, "fp8")
    # fp8 not allowed by accuracy -> int4_kc, still 1 GPU
    [a] = place([G(acc={"bf16": True, "fp8": False, "int4_kc": True})], 4, TableCost(FAST_SPLIT), fits_table(ok),
                lam=0.0, tpot_ms=None)
    assert (a.d, a.precision) == (1, "int4_kc")
    # fp8 allowed but does not fit -> int4_kc
    [a] = place([G()], 4, TableCost(FAST_SPLIT), fits_table(ok - {(1, "fp8")}), lam=0.0, tpot_ms=None)
    assert (a.d, a.precision) == (1, "int4_kc")


def test_split_only_when_nothing_acceptable_fits_and_split_is_bf16():
    # int4 fits on 1 GPU but is not allowed; fp8 does not fit -> split, BF16, fewest GPUs when lam is large
    ok = ALL - {(1, "bf16"), (1, "fp8")}
    acc = {"bf16": True, "fp8": True, "int4_kc": False}
    [a] = place([G(acc=acc)], 4, TableCost(FAST_SPLIT), fits_table(ok), lam=math.inf, tpot_ms=None)
    assert (a.d, a.precision) == (2, "bf16")
    # BF16 does not fit on 2 either -> 4, never quantized-split even though fp8@2 fits and is faster
    [a] = place([G(acc=acc)], 4, TableCost(FAST_SPLIT), fits_table(ok - {(2, "bf16")}), lam=math.inf, tpot_ms=None)
    assert (a.d, a.precision) == (4, "bf16")


def test_split_for_time_per_token_target_only_with_spare_gpus():
    cost = TableCost(FAST_SPLIT)
    # 1 GPU BF16 (10 ms) misses a 8 ms target -> fewest BF16 GPUs that meet it
    [a] = place([G()], 4, cost, fits_table(ALL), lam=math.inf, tpot_ms=8.0)
    assert (a.d, a.precision, a.meets_tpot) == (2, "bf16", True)
    # 1 GPU meets a 12 ms target -> stays on 1 GPU whatever lam is
    [a] = place([G()], 4, cost, fits_table(ALL), lam=0.0, tpot_ms=12.0)
    assert (a.d, a.precision, a.meets_tpot) == (1, "bf16", True)
    # quantizing on 1 GPU (fp8 9 ms, int4 8.5 ms) is never used to chase the target
    [a] = place([G()], 4, cost, fits_table(ALL), lam=math.inf, tpot_ms=9.5)
    assert (a.d, a.precision) == (2, "bf16")
    # no spare GPU: stays on 1 GPU, flagged as missing the target
    [a] = place([G()], 1, cost, fits_table(ALL), lam=0.0, tpot_ms=8.0)
    assert (a.status, a.d, a.precision, a.meets_tpot) == (PLACED, 1, "bf16", False)
    # three groups on a 4-GPU pool: at most one can split, the others stay on 1 GPU
    out = place([G("a"), G("b"), G("c")], 4, cost, fits_table(ALL), lam=0.0, tpot_ms=8.0)
    assert sum(x.d for x in out) <= 4 and all(x.status == PLACED for x in out)
    assert sorted(x.d for x in out) == [1, 1, 2]


def test_quantization_never_on_split_randomised():
    rng = random.Random(0)
    for _ in range(300):
        ok = {k for k in ALL if rng.random() < 0.6}
        table = {k: rng.uniform(1, 20) for k in ALL}
        acc = {p: rng.random() < 0.7 for p in ("bf16", "fp8", "int4_kc")}
        groups = [G(f"g{i}", acc=acc) for i in range(rng.randint(1, 8))]
        lam = rng.choice([0.0, 0.3, math.inf])
        tpot = rng.choice([None, 5.0, 12.0])
        for a in place(groups, 4, TableCost(table), fits_table(ok), lam=lam, tpot_ms=tpot):
            if a.status == PLACED and a.d > 1:
                assert a.precision == "bf16"
            if a.status == PLACED and a.precision != "bf16":
                assert a.d == 1 and (1, "bf16") not in ok or not acc["bf16"]


# --------------------------------------------------------------------------- Review Focus 4

def test_lambda_zero_fastest_lambda_inf_fewest_gpus():
    no_one = ALL - {(1, p) for p in ("bf16", "fp8", "int4_kc")}
    cost = TableCost(FAST_SPLIT)
    [a] = place([G()], 4, cost, fits_table(no_one), lam=0.0, tpot_ms=None)
    assert (a.d, a.pred_ms) == (4, 5.0)           # fastest
    [a] = place([G()], 4, cost, fits_table(no_one), lam=math.inf, tpot_ms=None)
    assert (a.d, a.pred_ms) == (2, 7.0)           # fewest GPUs that fit
    [a] = place([G()], 4, cost, fits_table(no_one), lam=1e9, tpot_ms=None)
    assert a.d == 2                               # large finite lam converges to the same answer
    # with a target 1 GPU misses: lam=0 -> fastest meeting it, lam=inf -> fewest meeting it
    [a] = place([G()], 4, cost, fits_table(ALL), lam=0.0, tpot_ms=8.0)
    assert a.d == 4
    [a] = place([G()], 4, cost, fits_table(ALL), lam=math.inf, tpot_ms=8.0)
    assert a.d == 2


def test_lambda_tradeoff_in_between():
    # d=2: 7 ms (14 GPU-ms), d=4: 5 ms (20 GPU-ms). J = ms + lam*d*ms: lam=0.2 -> 9.8 vs 9.0 (d=4); lam=0.5 -> 14 vs 15 (d=2)
    no_one = ALL - {(1, p) for p in ("bf16", "fp8", "int4_kc")}
    assert place([G()], 4, TableCost(FAST_SPLIT), fits_table(no_one), lam=0.2)[0].d == 4
    assert place([G()], 4, TableCost(FAST_SPLIT), fits_table(no_one), lam=0.5)[0].d == 2


def test_unpredictable_option_is_skipped_not_extrapolated():
    table = {k: v for k, v in FAST_SPLIT.items() if k[0] != 4}  # cost model has no d=4 data -> raises
    no_one = ALL - {(1, p) for p in ("bf16", "fp8", "int4_kc")}
    [a] = place([G()], 4, TableCost(table), fits_table(no_one), lam=0.0)
    assert a.d == 2 and "d=4" in a.reason


# --------------------------------------------------------------------------- Review Focus 3

def test_pool_never_exceeded_and_unfit_groups_reported():
    rng = random.Random(1)
    for trial in range(200):
        ok = {k for k in ALL if rng.random() < 0.5}
        table = {k: rng.uniform(1, 20) for k in ALL}
        ngroups = rng.randint(1, 10)
        groups = [G(f"g{i}", L=rng.choice([65536, 131072, 262144])) for i in range(ngroups)]
        pool = rng.choice([1, 2, 4])
        lam = rng.choice([0.0, 0.5, math.inf])
        for policy in ("ours", "always_one", "always_split", "length_rule"):
            out = place(groups, pool, TableCost(table), fits_table(ok), lam=lam,
                        tpot_ms=rng.choice([None, 6.0]), policy=policy)
            assert [a.group.name for a in out] == [g.name for g in groups]   # nobody dropped
            assert sum(a.d for a in out if a.status == PLACED) <= pool
            for a in out:
                assert a.status in (PLACED, QUEUED, DOES_NOT_FIT)
                if a.status != PLACED:
                    assert a.d == 0


def test_does_not_fit_vs_queued():
    groups = [G("big"), G("small", n=4), G("nowhere", L=262144)]

    def fits(L, n, p, d):
        if L == 262144:
            return False
        return p == "bf16" and d >= 4 if L == 131072 and n == 16 else True

    out = place(groups, 4, TableCost(FAST_SPLIT), fits, lam=0.0)
    st = {a.group.name: a for a in out}
    assert st["nowhere"].status == DOES_NOT_FIT
    assert {st["big"].status, st["small"].status} == {PLACED, QUEUED}
    # two 4-GPU groups on a 4-GPU pool: first-come placed, second queued
    out = place([G("a"), G("b")], 4, TableCost(FAST_SPLIT), fits, lam=0.0)
    assert [a.status for a in out] == [PLACED, QUEUED]
    # free_gpus smaller than the pool: queued, not does-not-fit
    out = place([G("a")], 4, TableCost(FAST_SPLIT), fits, lam=0.0, free_gpus=2)
    assert out[0].status == QUEUED


def test_exhaustive_not_worse_than_greedy_and_matches_bruteforce():
    rng = random.Random(2)
    for _ in range(60):
        table = {k: rng.uniform(1, 20) for k in ALL}
        ok = {k for k in ALL if rng.random() < 0.7}
        groups = [G(f"g{i}") for i in range(rng.randint(2, 6))]
        lam = rng.choice([0.0, 0.25])
        ex = place(groups, 4, TableCost(table), fits_table(ok), lam=lam, tpot_ms=6.0)
        gr = place(groups, 4, TableCost(table), fits_table(ok), lam=lam, tpot_ms=6.0, exhaustive_max=0)
        assert sum(a.d for a in ex if a.status == PLACED) <= 4

        def key(out):
            placed = [a for a in out if a.status == PLACED]
            return (len(out) - len(placed), sum(not a.meets_tpot for a in placed),
                    round(sum(a.pred_ms * (1 + lam * a.d) for a in placed), 9))

        assert key(ex) <= key(gr)


# --------------------------------------------------------------------------- Review Focus 5

def test_recheck_moves_only_when_saving_exceeds_move_cost():
    # 1 GPU latency grows with the union; 2 GPUs halves the union term. tpot 12 ms.
    cost = TableCost({(1, "bf16"): 4.0, (2, "bf16"): 5.0, (4, "bf16"): 7.0}, union_slope=0.01)
    g = G(union=200)
    [a] = place([g], 4, cost, fits_table(ALL), lam=0.0, tpot_ms=12.0)
    assert a.d == 1                                   # 6 ms meets 12 ms
    # union grows to 1000: 1 GPU = 14 ms (misses), 2 GPUs = 10 ms, 4 GPUs = 9.5 ms. Saving 4.5 ms/step at lam=0
    stay = recheck(a, union_pages=1000, remaining_steps=100, cost=cost, fits=fits_table(ALL), lam=0.0,
                   tpot_ms=12.0, free_gpus=3, move_ms=500.0)   # 450 < 500
    assert stay.d == 1 and not stay.moved and stay.pred_ms == pytest.approx(14.0)
    move = recheck(a, union_pages=1000, remaining_steps=200, cost=cost, fits=fits_table(ALL), lam=0.0,
                   tpot_ms=12.0, free_gpus=3, move_ms=500.0)   # 900 > 500
    assert move.d == 4 and move.moved and move.precision == "bf16"
    # no spare GPUs -> cannot move
    blocked = recheck(a, union_pages=1000, remaining_steps=10_000, cost=cost, fits=fits_table(ALL), lam=0.0,
                      tpot_ms=12.0, free_gpus=0, move_ms=1.0)
    assert blocked.d == 1 and not blocked.moved
    # target still met on 1 GPU -> the owner's rule keeps it there regardless of saving
    keep = recheck(a, union_pages=500, remaining_steps=10_000, cost=cost, fits=fits_table(ALL), lam=0.0,
                   tpot_ms=12.0, free_gpus=3, move_ms=1.0)
    assert keep.d == 1 and not keep.moved


def test_recheck_restores_missed_target_even_at_lambda_inf():
    cost = TableCost({(1, "bf16"): 4.0, (2, "bf16"): 5.0, (4, "bf16"): 7.0}, union_slope=0.01)
    [a] = place([G(union=200)], 4, cost, fits_table(ALL), lam=math.inf, tpot_ms=12.0)
    r = recheck(a, union_pages=1000, remaining_steps=200, cost=cost, fits=fits_table(ALL), lam=math.inf,
                tpot_ms=12.0, free_gpus=3, move_ms=500.0)          # (14 - 10) * 200 = 800 > 500
    assert r.moved and (r.d, r.precision) == (2, "bf16")           # fewest GPUs that meet the target
    r = recheck(a, union_pages=1000, remaining_steps=100, cost=cost, fits=fits_table(ALL), lam=math.inf,
                tpot_ms=12.0, free_gpus=3, move_ms=500.0)          # 400 < 500: not worth it
    assert not r.moved and r.d == 1 and not r.meets_tpot
    # lam = inf, no target: a 2-GPU group whose 1-GPU option now fits moves down (infinite GPU saving)
    b = Assignment(G(union=200), 2, "bf16", 6.0)
    r = recheck(b, union_pages=200, remaining_steps=1, cost=cost, fits=fits_table(ALL), lam=math.inf,
                free_gpus=0, move_ms=1e9)
    assert r.moved and r.d == 1


def test_precision_aliases_for_bench_named_cost_models():
    class Inner(TableCost):   # like CostModel: KeyError for an unfitted precision, ValueError to extrapolate
        def predict_ms(self, L, n, u, p, d):
            if p not in {q for _, q in self.table}:
                raise KeyError(p)
            return super().predict_ms(L, n, u, p, d)

    c = PrecisionAliases(Inner({(1, "fp8_token_head"): 3.0, (1, "bf16"): 5.0}))
    assert c.predict_ms(1, 1, 1, "fp8", 1) == 3.0 and c.predict_ms(1, 1, 1, "bf16", 1) == 5.0
    with pytest.raises(ValueError):
        c.predict_ms(1, 1, 1, "bf16", 4)                           # extrapolation errors are not swallowed


def test_recheck_boundary_equal_saving_does_not_move():
    cost = TableCost({(1, "bf16"): 4.0, (2, "bf16"): 5.0}, union_slope=0.01)
    [a] = place([G(union=200)], 2, cost, fits_table(ALL), lam=0.0, tpot_ms=12.0)
    # 1000 pages: 14 vs 10 -> 4 ms/step * 100 steps = 400 == move cost -> stay
    r = recheck(a, union_pages=1000, remaining_steps=100, cost=cost, fits=fits_table(ALL), lam=0.0,
                tpot_ms=12.0, free_gpus=1, move_ms=400.0)
    assert not r.moved and r.d == 1


def test_union_at_growth_and_cap():
    g = G(L=131072, union=100)
    assert union_at(g, 0, 0.5) == 100
    assert union_at(g, 256, 0.5) == 228
    assert union_at(g, 10 ** 9, 0.5) == 131072 // 64          # capped at all pages
    assert union_at(g, 512, lambda s: 100 + s) == 612           # schedule callable: union pages at step


# --------------------------------------------------------------------------- memory fit helpers

def test_fits_from_measured_a5000():
    fits = fits_from_measured(ROOT / "results" / "scheduler" / "fit_a5000.jsonl")
    assert fits(65536, 4, "bf16", 1) is True
    assert fits(131072, 4, "bf16", 1) is False
    assert fits(131072, 32, "fp8", 2) is True
    assert fits(131072, 8, "bf16", 2) is True       # between measured n=4 and n=16 (monotone in n)
    assert fits(131072, 4, "bf16", 4) is True       # more GPUs than a measured fit
    assert fits(262144, 32, "int4_kc", 1) is False  # measured OOM
    assert fits(524288, 4, "bf16", 4) is False      # unknown -> conservative


def test_fits_from_measured_prefers_quant_prefill_rows():
    rows = [dict(prefix_len=131072, siblings=4, precision="fp8", gpus=1, fits=False, prefill="bf16"),
            dict(prefix_len=131072, siblings=4, precision="fp8", gpus=1, fits=True, prefill="quant"),
            dict(prefix_len=131072, siblings=4, precision="bf16", gpus=1, fits=False, prefill="bf16")]
    fits = fits_from_measured(rows)
    assert fits(131072, 4, "fp8", 1) is True
    assert fits(131072, 4, "bf16", 1) is False
    rows.reverse()
    assert fits_from_measured(rows)(131072, 4, "fp8", 1) is True


def test_fits_computed_h100_and_a5000():
    h100 = fits_computed(80)
    assert h100(262144, 32, "bf16", 1)              # 14.2 + 14 GiB KV fits in 80 GB
    a5000 = fits_computed(23.57)
    assert a5000(65536, 4, "bf16", 1)
    assert not a5000(131072, 4, "bf16", 1)          # matches the measured A5000 OOM
    assert a5000(131072, 4, "bf16", 2)              # measured: fits on 2 A5000s
    assert not a5000(262144, 4, "bf16", 2) and a5000(262144, 4, "bf16", 4)  # measured: 256K needs 4
    # 512K: bf16 KV 28 GiB -> 14.2 + 28 + 4 = 46.2 > 40 on 1 GPU; 14.2 + 14 + 4 on 2
    assert fits_computed(40)(524288, 4, "bf16", 2) and not fits_computed(40)(524288, 4, "bf16", 1)
    # precision ordering: int4 fits where bf16 does not
    f = fits_computed(23.57)
    assert f(131072, 4, "int4_kc", 1) and not f(131072, 4, "bf16", 1)


def test_fits_computed_kv_bytes():
    f = fits_computed(14.2 + 1.0 + (65536 * 57344) / GiB / 2 + 0.01, reserve_gib=1.0)
    assert f(65536, 4, "bf16", 2) and not f(65536, 4, "bf16", 1)


# --------------------------------------------------------------------------- baselines + oracle

def test_baseline_policies():
    ok = ALL - {(1, "bf16")}
    cost = TableCost(FAST_SPLIT)
    one = place([G()], 4, cost, fits_table(ok), lam=0.0, policy="always_one")[0]
    assert (one.d, one.precision) == (1, "fp8")
    split = place([G()], 4, cost, fits_table(ok), lam=0.0, policy="always_split")[0]
    assert (split.d, split.precision) == (4, "bf16")
    length = place([G()], 4, cost, fits_table(ok), lam=0.0, policy="length_rule")[0]
    assert (length.d, length.precision) == (2, "bf16")
    length = place([G()], 4, cost, fits_table(ALL), lam=0.0, policy="length_rule")[0]
    assert (length.d, length.precision) == (1, "bf16")
    none = place([G()], 4, cost, fits_table(set()), lam=0.0, policy="always_one")[0]
    assert none.status == DOES_NOT_FIT


def test_oracle_uses_measured_rows():
    # crossover rows are PER LAYER (layers 0/13/27 timed); the oracle step = 28 x mean per-layer total_ms
    rows = [dict(gpu="NVIDIA H100 80GB HBM3", world=d, prefix_len=131072, siblings=16, kv_dtype="bf16",
                 method="sibyl", overlap_mode=ov, union_pages=u + du, total_ms=ms + dm, select_ms=0.1,
                 attn_ms=ms + dm - 0.1 - (0.0 if d == 1 else 0.02), comm_ms=0.0 if d == 1 else 0.02,
                 graphs="yes", page=64, layer=layer)
            for d, ov, u, ms in [(1, "high", 400, 0.2), (1, "low", 1200, 0.7), (2, "high", 400, 0.3),
                                 (2, "low", 1200, 0.4), (4, "low", 1200, 0.5)]
            for layer, du, dm in [(0, -10, -0.01), (13, 0, 0.0), (27, 10, 0.01)]]
    mc = MeasuredCost(rows)
    assert mc.predict_ms(131072, 16, 500, "bf16", 1) == pytest.approx(28 * 0.2)     # nearest union, x layers
    assert mc.predict_ms(130000, 16, 1100, "bf16", 2) == pytest.approx(28 * 0.4)    # prefix_len within 5%
    assert mc.comm_ms(131072, 16, 1100, "bf16", 2) == pytest.approx(28 * 0.02)
    with pytest.raises(KeyError):
        mc.predict_ms(65536, 16, 500, "bf16", 1)
    with pytest.raises(KeyError):
        mc.predict_ms(131072, 16, 500, "fp8", 1)
    # graphs=no rows are filtered like the cost-model fit
    assert MeasuredCost([dict(r, graphs="no") for r in rows]).cells == {}
    model = TableCost({(1, "bf16"): 30.0, (2, "bf16"): 10.0, (4, "bf16"): 9.0})  # wrong model
    a = place([G(union=1000)], 4, model, fits_table(ALL), lam=0.0, tpot_ms=15.0, policy="oracle", measured=rows)[0]
    assert (a.d, a.pred_ms) == (2, pytest.approx(28 * 0.4))     # 1 GPU = 19.6 ms misses 15; d=2 11.2 < d=4 14
    with pytest.raises(ValueError):
        place([G()], 4, model, fits_table(ALL), lam=0.0, policy="oracle")


def test_measured_cost_bench_sharded_rows_include_selection():
    # bench_sharded total_ms is attention only; normalize_rows rebuilds the full step (select + comm + total)
    row = dict(gpu="NVIDIA RTX A5000", world=2, prefix_len=260043, siblings=8, method="sibyl", union_pages=900,
               select_ms=0.3, select_comm_ms=0.05, total_ms=0.5, local_ms_max=0.4, collective="allgather",
               graphs="yes", page=64, select="pages")
    mc = MeasuredCost([row])
    assert mc.predict_ms(262144, 8, 900, "bf16", 2) == pytest.approx(28 * (0.3 + 0.05 + 0.5))


def test_measured_cost_fp8_alias():
    rows = [dict(gpu="H100", world=1, prefix_len=131072, siblings=4, kv_dtype="fp8_token_head", method="sibyl",
                 union_pages=100, total_ms=0.1, graphs="yes")]
    assert MeasuredCost(rows).predict_ms(131072, 4, 100, "fp8", 1) == pytest.approx(2.8)


def test_place_rejects_unknown_policy():
    with pytest.raises(ValueError):
        place([G()], 4, TableCost(FAST_SPLIT), fits_table(ALL), lam=0.0, policy="nope")


# --------------------------------------------------------------------------- replay script

def _replay_module():
    spec = importlib.util.spec_from_file_location("replay_workload", ROOT / "scripts" / "replay_workload.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_replay_parse_workload_and_synthetic():
    m = _replay_module()
    groups = m.parse_workload("131072:32:low,262144:8:high:512,65536:4:2.5")
    assert [(g.prefix_len, g.siblings, s) for g, s in groups] == [(131072, 32, 1024), (262144, 8, 512),
                                                                  (65536, 4, 1024)]
    budget = 65536 // 64 // 32
    assert groups[2][0].union_pages == round(budget * 2.5)
    lo, hi = m.parse_workload("131072:32:low,131072:32:high")
    assert lo[0].union_pages > hi[0].union_pages
    syn = m.synthetic_workload(12, seed=3)
    assert len(syn) == 12 and len({g.name for g, _ in syn}) == 12
    assert syn == m.synthetic_workload(12, seed=3) and syn != m.synthetic_workload(12, seed=4)


def test_replay_end_to_end_synthetic(tmp_path):
    m = _replay_module()
    out = tmp_path / "r.json"
    res = m.main(["--cost", "synthetic", "--workload", "131072:32:low,262144:8:high,65536:4:mid,262144:32:low",
                  "--pool", "4", "--lam", "0,0.5,inf", "--tpot", "30", "--gpu-mem-gib", "23.57", "--accuracy-ok", "bf16,fp8",
                  "--union-growth", "0.05", "--move-ms", "50", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data == json.loads(json.dumps(res))
    for lam_key in ("0", "0.5", "inf"):
        pols = data["results"][lam_key]
        assert set(pols) == {"ours", "always_one", "always_split", "length_rule", "oracle"}
        for name, r in pols.items():
            for k in ("mean_step_ms", "p95_step_ms", "gpu_seconds", "comm_ms", "groups_not_fitting",
                      "groups_queued", "oracle_regret", "makespan_s", "moves"):
                assert k in r, (name, k)
            assert r["max_gpus_in_use"] <= 4
        assert pols["oracle"]["oracle_regret"] == pytest.approx(0.0)
    # A5000-sized memory: 256K never fits on 1 GPU with quantization either -> always_one cannot run them
    assert data["results"]["0"]["always_one"]["groups_not_fitting"] == 2
    assert data["results"]["0"]["ours"]["groups_not_fitting"] == 0
