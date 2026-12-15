import pytest

from sibylkv_exp.sparse_analysis import summarize


def _needle_run(seed, prefix_len, settings):
    return dict(prefix_len=prefix_len, args=dict(task="needle", model="m/Model-7B", prefix_tokens=prefix_len,
                                                 siblings=5, seed=seed), settings=settings)


def test_needle_accuracy_pools_seeds_with_wilson_interval():
    # seed 0: dense 5/5, topk 3/5;  seed 1: dense 3/5, topk 5/5  ->  dense 8/10, topk 8/10
    runs = [
        _needle_run(0, 1000, {
            "dense": dict(mode="dense", topk_ratio=None, block_size=None, correct=[1, 1, 1, 1, 1],
                          prefix_tokens_attended=1000),
            "topk_tok@k0.03": dict(mode="topk_tok", topk_ratio=0.03, block_size=None, correct=[1, 0, 1, 0, 1],
                                   prefix_tokens_attended=30)}),
        _needle_run(1, 1000, {
            "dense": dict(mode="dense", topk_ratio=None, block_size=None, correct=[1, 0, 1, 0, 1],
                          prefix_tokens_attended=1000),
            "topk_tok@k0.03": dict(mode="topk_tok", topk_ratio=0.03, block_size=None, correct=[1, 1, 1, 1, 1],
                                   prefix_tokens_attended=50)}),
    ]
    rows = {r["setting"]: r for r in summarize(runs)}
    assert set(rows) == {"dense", "topk_tok@k0.03"}
    top = rows["topk_tok@k0.03"]
    assert (top["questions"], top["correct"], top["seeds"]) == (10, 8, 2)
    assert top["accuracy"] == pytest.approx(0.8)
    # Wilson 95% interval for 8/10 (textbook value): 0.490 .. 0.943
    assert top["ci_low"] == pytest.approx(0.4902, abs=1e-3)
    assert top["ci_high"] == pytest.approx(0.9433, abs=1e-3)
    assert top["prefix_frac_attended"] == pytest.approx(0.04)
    assert (top["model"], top["prefix_tokens"], top["task"]) == ("Model-7B", 1000, "needle")
    assert rows["dense"]["prefix_frac_attended"] == pytest.approx(1.0)


def test_runs_with_different_prefix_lengths_stay_separate():
    runs = [_needle_run(0, 1000, {"dense": dict(mode="dense", topk_ratio=None, block_size=None, correct=[1],
                                                prefix_tokens_attended=1000)}),
            _needle_run(0, 2000, {"dense": dict(mode="dense", topk_ratio=None, block_size=None, correct=[0],
                                                prefix_tokens_attended=2000)})]
    rows = summarize(runs)
    assert sorted((r["prefix_tokens"], r["accuracy"]) for r in rows) == [(1000, 1.0), (2000, 0.0)]


def test_fidelity_averages_kl_and_agreement_over_seeds():
    runs = [dict(prefix_len=1000, args=dict(task="fidelity", model="m/M", prefix_tokens=1000, siblings=8, seed=s),
                 settings={"union_blk@k0.03_b16": dict(mode="union_blk", topk_ratio=0.03, block_size=16,
                                                       kl_mean=kl, top1_agreement=ag, delta_nll_mean=0.0,
                                                       prefix_tokens_attended=200, union_factor_blk=2.0)})
            for s, kl, ag in ((0, 0.01, 0.9), (1, 0.03, 1.0))]
    (row,) = summarize(runs)
    assert row["kl_mean"] == pytest.approx(0.02)
    assert row["top1_agreement"] == pytest.approx(0.95)
    assert row["prefix_frac_attended"] == pytest.approx(0.2)
    assert row["union_factor_blk"] == pytest.approx(2.0)
