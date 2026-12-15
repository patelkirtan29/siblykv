"""CPU-only (and torch-free) tests for sibylkv_exp: config, workloads, sweep runner, analysis.
Run:  python -m pytest -q tests/test_overlap_experiments.py"""
import csv
import json
import os
import sys

import pytest

from sibylkv_exp import analysis, checks, runner
from sibylkv_exp.config import ConfigError, ExperimentConfig, SweepSpec
from sibylkv_exp.workloads import (DEFAULT_QUESTIONS, build_suffix_batch, common_prefix_len,
                                   load_questions, select_questions, split_shared_prefix)


# ---------------------------------------------------------------- config
def test_config_defaults_match_measure_overlap_defaults():
    c = ExperimentConfig()
    assert (c.siblings, c.topk, c.block_size, c.prefix_tokens, c.steps, c.temperature) == (8, 512, 64, 16384, 128, 0.8)


@pytest.mark.parametrize("kw", [
    dict(workload="nope"), dict(siblings=1), dict(topk_ratio=0), dict(topk_ratio=1.5), dict(block_size=0),
    dict(prefix_tokens=8, block_size=64), dict(steps=0), dict(temperature=0), dict(seed=-1), dict(siblings=2.5),
    dict(workload="many_questions", question="q"), dict(workload="best_of_n", questions_file="q.txt"),
    dict(workload="many_questions", siblings=len(DEFAULT_QUESTIONS) + 1),
])
def test_config_rejects_invalid(kw):
    with pytest.raises(ConfigError):
        ExperimentConfig(**kw)


def test_many_questions_allows_more_siblings_with_questions_file():
    ExperimentConfig(workload="many_questions", siblings=40, questions_file="q.txt")


def test_run_id_deterministic_unique_and_filesystem_safe():
    a, b = ExperimentConfig(seed=0), ExperimentConfig(seed=0)
    assert a.run_id == b.run_id
    assert ExperimentConfig(seed=1).run_id != a.run_id
    assert ExperimentConfig(model="other/model").run_id != a.run_id   # hash covers non-axis fields
    assert all(ch.isalnum() or ch in "._-" for ch in a.run_id)
    assert a.run_id.startswith("best_of_n_n8_k0.03125_b64_p16384_s0_")


def test_cli_args_roundtrip_values(tmp_path):
    c = ExperimentConfig(workload="many_questions", siblings=4, topk_ratio=0.0625, prefix_tokens=4096,
                         seed=3, doc="d.txt", questions_file="q.txt")
    a = c.cli_args(tmp_path)
    get = lambda f: a[a.index(f) + 1]
    assert get("--workload") == "many_questions" and get("--siblings") == "4"
    assert get("--topk") == "256" and get("--seed") == "3" and get("--tag") == c.run_id
    assert get("--doc") == "d.txt" and get("--questions-file") == "q.txt" and "--question" not in a


def test_cli_args_accepted_by_measure_overlap_parser():
    """Every flag we emit is declared in measure_overlap.py's argparse (source check: no torch import)."""
    src = (runner.REPO / "scripts" / "measure_overlap.py").read_text()
    for flag in ExperimentConfig(workload="many_questions", doc="d", questions_file="q").cli_args("o") + \
            ExperimentConfig(question="q").cli_args("o"):
        if flag.startswith("--"):
            assert f'"{flag}"' in src, flag


def test_sweep_expand_order_dedupe_and_validation():
    spec = SweepSpec.from_dict(dict(name="s", base=dict(steps=4),
                                    grid=dict(seed=[0, 1], workload=["best_of_n", "many_questions"], siblings=[2, 4])))
    cfgs = spec.expand()
    assert len(cfgs) == 8 and len({c.run_id for c in cfgs}) == 8
    assert [c.seed for c in cfgs] == [0] * 4 + [1] * 4        # seed-major
    assert all(c.steps == 4 for c in cfgs)
    again = SweepSpec.from_dict(spec.to_dict()).expand()
    assert [c.run_id for c in again] == [c.run_id for c in cfgs]


def test_sweep_multiple_grids_union_and_dedupe():
    spec = SweepSpec.from_dict(dict(name="s", grids=[dict(siblings=[2, 4]), dict(siblings=[4, 8])]))
    assert [c.siblings for c in spec.expand()] == [2, 4, 8]


@pytest.mark.parametrize("d", [
    dict(name="s", grid=dict(bogus=[1])), dict(name="s", base=dict(siblings=2), grid=dict(siblings=[2])),
    dict(name="s", grid=dict(siblings=[])), dict(name="s", base=dict(bogus=1)), dict(name="bad name"),
    dict(name="s", grid={}, grids=[{}]), dict(name="s", extra=1), dict(grid={}),
])
def test_sweep_rejects_bad_specs(d):
    with pytest.raises(ConfigError):
        SweepSpec.from_dict(d).expand()


def test_sweep_expand_surfaces_invalid_combination():
    with pytest.raises(ConfigError):
        SweepSpec.from_dict(dict(name="s", grid=dict(topk_ratio=[0.5, 2.0]))).expand()


def test_shipped_sweep_specs_are_valid():
    specs = sorted((runner.REPO / "configs" / "sweeps").glob("*.json"))
    assert len(specs) >= 6
    for path in specs:
        spec = SweepSpec.load(path)
        assert spec.expand() and {c.workload for c in spec.expand()} == {"best_of_n", "many_questions"}, path
        for c in spec.expand():  # shipped documents and question files exist (paths relative to the repo)
            for f in (c.doc, c.questions_file):
                assert f is None or (runner.REPO / f).is_file(), f


def test_shipped_question_bank_supports_16_siblings():
    qs = load_questions(runner.REPO / "data" / "questions" / "general.txt")
    assert len(qs) == len(set(qs)) >= 16


# ---------------------------------------------------------------- workloads
def test_select_questions_deterministic_distinct_nested():
    a = select_questions(DEFAULT_QUESTIONS, 8, seed=1)
    assert a == select_questions(DEFAULT_QUESTIONS, 8, seed=1)
    assert len(set(a)) == 8
    assert select_questions(DEFAULT_QUESTIONS, 4, seed=1) == a[:4]
    assert select_questions(DEFAULT_QUESTIONS, 8, seed=2) != a
    with pytest.raises(ValueError):
        select_questions(["x"], 2, 0)


def test_default_bank_is_distinct():
    assert len(set(DEFAULT_QUESTIONS)) == len(DEFAULT_QUESTIONS) >= 16


def test_load_questions_skips_blank_lines(tmp_path):
    p = tmp_path / "q.txt"
    p.write_text("a?\n\n  b?  \n")
    assert load_questions(p) == ["a?", "b?"]
    p.write_text("\n\n")
    with pytest.raises(ValueError):
        load_questions(p)


def test_split_shared_prefix_many_questions():
    doc = [1, 2, 3, 4, 5]
    prompts = [doc + [10, 11], doc + [20], doc + [30, 31, 32]]
    prefix, sfx = split_shared_prefix(prompts)
    assert prefix == doc and sfx == [[10, 11], [20], [30, 31, 32]]
    assert all(prefix + s == p for s, p in zip(sfx, prompts))


def test_split_shared_prefix_identical_prompts_keeps_one_suffix_token():
    prefix, sfx = split_shared_prefix([[1, 2, 3]] * 3)       # best-of-n degenerate case
    assert prefix == [1, 2] and sfx == [[3]] * 3
    assert common_prefix_len([[1, 2], [1, 2, 3]]) == 1


def test_build_suffix_batch_left_pads_with_masks_and_positions():
    b = build_suffix_batch([[7, 8, 9], [5], [6, 6]], pad_id=0, prefix_len=100)
    assert b["lengths"] == [3, 1, 2]
    assert b["input_ids"] == [[7, 8, 9], [0, 0, 5], [0, 6, 6]]
    assert b["attention_mask"] == [[1, 1, 1], [0, 0, 1], [0, 1, 1]]
    assert b["position_ids"][0] == [100, 101, 102]
    assert b["position_ids"][1][-1] == 100 and b["position_ids"][2][1:] == [100, 101]
    assert all(m[-1] == 1 for m in b["attention_mask"])      # last column always real
    with pytest.raises(ValueError):
        build_suffix_batch([[1], []], 0, 10)


# ---------------------------------------------------------------- runner
def write_fake_csv(path, steps, layers=2, overlap=0.5, n=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runner.CSV_FIELDS))
        w.writeheader()
        for s in range(steps):
            for l in range(layers):
                uf = 1 + (n - 1) * (1 - overlap) + 0.01 * l
                w.writerow(dict(step=s, layer=l, n_distinct=n, jaccard_tok=overlap, jaccard_blk=overlap,
                                union_factor_blk=uf, implied_overlap_blk=overlap, blocks_per_sibling=10.0,
                                prefix_mass_in_topk=0.8))


class FakeExecutor:
    """Stands in for measure_overlap.py: writes a valid CSV, or fails for run_ids in `fail`."""

    def __init__(self, fail=(), partial=()):
        self.calls, self.fail, self.partial = [], set(fail), set(partial)

    def __call__(self, cmd, log_path, timeout):
        a = cmd[2:]
        tag, outdir = a[a.index("--tag") + 1], a[a.index("--outdir") + 1]
        steps, n = int(a[a.index("--steps") + 1]), int(a[a.index("--siblings") + 1])
        self.calls.append(tag)
        with open(log_path, "a") as f:
            f.write("fake log\n")
        if tag in self.fail:
            return 1
        write_fake_csv(__import__("pathlib").Path(outdir) / f"overlap_{tag}.csv",
                       steps - 1 if tag in self.partial else steps, n=n)
        return 0


def small_spec(name="t"):
    return SweepSpec.from_dict(dict(name=name, base=dict(steps=3), grid=dict(seed=[0, 1], siblings=[2, 4])))


def test_run_sweep_runs_all_then_skips_all(tmp_path):
    ex = FakeExecutor()
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, log=lambda *_: None)
    assert c["done"] == 4 and len(ex.calls) == 4
    ex2 = FakeExecutor()
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex2, log=lambda *_: None)
    assert c["skipped"] == 4 and c["done"] == 0 and ex2.calls == []


def test_run_sweep_resumes_failed_runs_only(tmp_path):
    spec = small_spec()
    bad = spec.expand()[1].run_id
    c = runner.run_sweep(spec, tmp_path, executor=FakeExecutor(fail=[bad]), log=lambda *_: None)
    assert (c["done"], c["failed"]) == (3, 1)
    st = runner.read_status(runner.SweepPaths(tmp_path, "t"), bad)
    assert st["state"] == "failed" and st["attempts"] == 1 and "exit code 1" in st["error"]
    ex = FakeExecutor()
    c = runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)
    assert ex.calls == [bad] and c["done"] == 1
    assert runner.read_status(runner.SweepPaths(tmp_path, "t"), bad)["state"] == "done"


def test_failed_run_stops_retrying_after_max_attempts(tmp_path):
    spec = small_spec()
    bad = spec.expand()[0].run_id
    for _ in range(2):
        runner.run_sweep(spec, tmp_path, executor=FakeExecutor(fail=[bad]), max_attempts=2, log=lambda *_: None)
    ex = FakeExecutor()
    c = runner.run_sweep(spec, tmp_path, executor=ex, max_attempts=2, log=lambda *_: None)
    assert c["exhausted"] == 1 and bad not in ex.calls
    runner.run_sweep(spec, tmp_path, executor=ex, max_attempts=3, log=lambda *_: None)
    assert bad in ex.calls


def test_crashed_running_and_truncated_outputs_are_rerun(tmp_path):
    spec = small_spec()
    cfgs = spec.expand()
    paths = runner.SweepPaths(tmp_path, "t")
    runner.atomic_write_json(paths.status(cfgs[0].run_id), dict(state="running", attempts=0))  # killed mid-run
    runner.run_sweep(spec, tmp_path, executor=FakeExecutor(partial=[cfgs[1].run_id]), log=lambda *_: None)
    assert runner.read_status(paths, cfgs[1].run_id)["state"] == "failed"     # truncated CSV -> verification fails
    ex = FakeExecutor()
    runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)
    assert ex.calls == [cfgs[1].run_id]


def test_status_lost_but_output_valid_is_adopted_not_rerun(tmp_path):
    spec = small_spec()
    c0 = spec.expand()[0]
    paths = runner.SweepPaths(tmp_path, "t")
    write_fake_csv(paths.csv(c0.run_id), 3, n=c0.siblings)
    ex = FakeExecutor()
    runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)
    assert c0.run_id not in ex.calls and runner.read_status(paths, c0.run_id)["state"] == "done"


def test_interrupt_marks_run_and_resumes(tmp_path):
    spec = small_spec()

    def boom(cmd, log_path, timeout):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run_sweep(spec, tmp_path, executor=boom, log=lambda *_: None)
    first = spec.expand()[0].run_id
    assert runner.read_status(runner.SweepPaths(tmp_path, "t"), first)["state"] == "interrupted"
    ex = FakeExecutor()
    assert runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)["done"] == 4


def test_dry_run_writes_nothing_and_force_reruns(tmp_path):
    ex = FakeExecutor()
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, dry_run=True, log=lambda *_: None)
    assert c["pending"] == 4 and ex.calls == [] and not (tmp_path / "t").exists()
    runner.run_sweep(small_spec(), tmp_path, executor=ex, log=lambda *_: None)
    ex2 = FakeExecutor()
    runner.run_sweep(small_spec(), tmp_path, executor=ex2, force=True, log=lambda *_: None)
    assert len(ex2.calls) == 4


def test_only_and_limit(tmp_path):
    ex = FakeExecutor()
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, only="_s1_", limit=1, log=lambda *_: None)
    assert len(ex.calls) == 1 and "_s1_" in ex.calls[0] and c["pending"] == 1


def test_shards_partition_the_sweep_disjointly(tmp_path):
    spec = SweepSpec.from_dict(dict(name="t", base=dict(steps=3), grid=dict(seed=[0, 1, 2], siblings=[2, 4, 8])))
    seen = []
    for i in range(4):
        ex = FakeExecutor()
        runner.run_sweep(spec, tmp_path, executor=ex, shard=(i, 4), log=lambda *_: None)
        seen += ex.calls
    assert sorted(seen) == sorted(c.run_id for c in spec.expand())        # every run exactly once


@pytest.mark.parametrize("bad", ["4/4", "-1/2", "1", "a/b", "1/0"])
def test_parse_shard_rejects_bad(bad):
    with pytest.raises(ValueError):
        runner.parse_shard(bad)


def test_subprocess_executor_logs_and_returns_code(tmp_path):
    log = tmp_path / "l.txt"
    assert runner.subprocess_executor([sys.executable, "-c", "print('hi')"], log) == 0
    assert runner.subprocess_executor([sys.executable, "-c", "import sys;sys.exit(3)"], log) == 3
    assert "hi" in log.read_text()


class FakeMain:
    """Stands in for measure_overlap.main: records argv and the shared model cache."""

    def __init__(self, error=None):
        self.calls, self.error = [], error

    def __call__(self, argv, models=None):
        print("hello from run")
        models.setdefault("m", object())
        self.calls.append((argv, id(models["m"])))
        if self.error:
            raise self.error
        FakeExecutor()(["py", "script"] + argv, os.devnull, None)               # writes the CSV


def test_in_process_executor_runs_sweep_and_reuses_models(tmp_path):
    fm = FakeMain()
    ex = runner.InProcessExecutor(main=fm)
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, log=lambda *_: None)
    assert c["done"] == 4 and len({mid for _, mid in fm.calls}) == 1           # model loaded once
    log = runner.SweepPaths(tmp_path, "t").log(small_spec().expand()[0].run_id).read_text()
    assert "hello from run" in log and "(in-process)" in log


def test_in_process_executor_records_failure_and_continues(tmp_path):
    ex = runner.InProcessExecutor(main=FakeMain(error=ValueError("bad input")))
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, log=lambda *_: None)
    assert c["failed"] == 4 and not ex.abort
    st = runner.read_status(runner.SweepPaths(tmp_path, "t"), small_spec().expand()[0].run_id)
    assert "ValueError: bad input" in st["log_tail"]


def test_in_process_executor_aborts_on_cuda_error(tmp_path):
    ex = runner.InProcessExecutor(main=FakeMain(error=RuntimeError("CUDA error: device-side assert triggered")))
    c = runner.run_sweep(small_spec(), tmp_path, executor=ex, log=lambda *_: None)
    assert c["failed"] == 1 and ex.abort                                      # stopped after the first
    ex2 = FakeExecutor()
    assert runner.run_sweep(small_spec(), tmp_path, executor=ex2, log=lambda *_: None)["done"] == 4


def test_run_sweep_script_dry_run_cli(tmp_path, capsys):
    sys.path.insert(0, str(runner.REPO / "scripts"))
    import run_sweep
    rc = run_sweep.main([str(runner.REPO / "configs/sweeps/overlap_smoke.json"), "--root", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "pending=4" in out and "--workload many_questions" in out


# ---------------------------------------------------------------- analysis
def test_predicted_union_factor_bounds():
    assert analysis.predicted_union_factor(8, 1.0) == pytest.approx(1.0)
    assert analysis.predicted_union_factor(8, 0.0) == pytest.approx(8.0)
    assert 1 < analysis.predicted_union_factor(8, 0.5) < 8


def test_step_curves_median_over_layers():
    rows = [dict(step=s, layer=l, **{m: float(v) for m in analysis.METRICS})
            for s in range(2) for l, v in enumerate([1, 5, 9])]
    steps, vals = analysis.step_curves(rows)["jaccard_blk"]
    assert steps == [0, 1] and vals == [5, 5]


def make_sweep(tmp_path, overlaps):
    """overlaps: {(workload, n, seed): overlap}. Produces a finished fake sweep."""
    spec = SweepSpec.from_dict(dict(
        name="a", base=dict(steps=4), reference=dict(siblings=4),
        grid=dict(seed=sorted({k[2] for k in overlaps}), workload=sorted({k[0] for k in overlaps}),
                  siblings=sorted({k[1] for k in overlaps}))))

    def ex(cmd, log_path, timeout):
        a = cmd[2:]
        tag = a[a.index("--tag") + 1]
        cfg = next(c for c in spec.expand() if c.run_id == tag)
        write_fake_csv(runner.SweepPaths(tmp_path, "a").csv(tag), 4, overlap=overlaps[(cfg.workload, cfg.siblings, cfg.seed)],
                       n=cfg.siblings)
        return 0

    runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)
    return spec


OVERLAPS = {(w, n, s): o + 0.02 * s for w, o in (("best_of_n", 0.9), ("many_questions", 0.4))
            for n in (2, 4) for s in (0, 1)}


def test_aggregate_groups_seeds_and_values(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    records, skipped = analysis.load_runs(tmp_path, "a")
    assert len(records) == 8 and skipped == []
    groups = analysis.aggregate(records)
    assert len(groups) == 4 and all(g["n_seeds"] == 2 and g["seeds"] == [0, 1] for g in groups)
    g = next(g for g in groups if g["workload"] == "many_questions" and g["siblings"] == 4)
    mean, std = g["metrics"]["implied_overlap_blk"]
    assert mean == pytest.approx(0.41) and std == pytest.approx(0.02 / 2 ** 0.5)   # seeds 0,1 -> 0.40, 0.42
    uf, _ = g["metrics"]["union_factor_blk"]
    assert uf == pytest.approx(1 + 3 * (1 - 0.41) + 0.005)                    # median of layers 0,1 offsets
    assert g["metrics"]["gather_savings"][0] == pytest.approx(4 / uf, rel=0.02)
    steps, mean_curve, std_curve = g["curves"]["jaccard_blk"]
    assert steps == [0, 1, 2, 3] and len(mean_curve) == len(std_curve) == 4


def test_union_factor_orders_workloads(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    groups = analysis.aggregate(analysis.load_runs(tmp_path, "a")[0])
    uf = {(g["workload"], g["siblings"]): g["metrics"]["union_factor_blk"][0] for g in groups}
    assert uf[("best_of_n", 4)] < uf[("many_questions", 4)] <= 4
    assert uf[("many_questions", 2)] < uf[("many_questions", 4)]


def test_load_runs_excludes_failed_and_incomplete(tmp_path):
    spec = make_sweep(tmp_path, OVERLAPS)
    paths = runner.SweepPaths(tmp_path, "a")
    victim = spec.expand()[0].run_id
    paths.csv(victim).unlink()
    runner.atomic_write_json(paths.status(spec.expand()[1].run_id), dict(state="failed", attempts=1))
    records, skipped = analysis.load_runs(tmp_path, "a")
    assert len(records) == 6 and {r for r, _ in skipped} == {victim, spec.expand()[1].run_id}


def test_load_runs_without_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.load_runs(tmp_path, "missing")


def test_default_reference_and_slicing(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    groups = analysis.aggregate(analysis.load_runs(tmp_path, "a")[0])
    ref = analysis.default_reference(groups, {"siblings": 4})
    assert ref["siblings"] == 4 and ref["block_size"] == 64
    assert len(analysis.at_reference(groups, ref)) == 2
    assert len(analysis.at_reference(groups, ref, vary="siblings")) == 4


def test_analyze_writes_tables_and_plots(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    res = analysis.analyze(tmp_path, "a", log=lambda *_: None)
    out = tmp_path / "a" / "analysis"
    assert res["records"] == 8 and {"runs.csv", "summary.csv"} <= set(res["files"])
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert len(rows) == 4 and "union_factor_blk_mean" in rows[0] and "gather_savings_std" in rows[0]
    assert len(list(csv.DictReader(open(out / "runs.csv")))) == 8
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    for f in ("overlap_curves.png", "overlap_vs_params.png", "union_factor.png"):
        assert (out / f).stat().st_size > 1000, f


def test_analyze_deterministic_tables(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    analysis.analyze(tmp_path, "a", plots=False, log=lambda *_: None)
    first = (tmp_path / "a/analysis/summary.csv").read_text()
    analysis.analyze(tmp_path, "a", plots=False, log=lambda *_: None)
    assert (tmp_path / "a/analysis/summary.csv").read_text() == first


def test_analyze_cli(tmp_path, capsys):
    make_sweep(tmp_path, OVERLAPS)
    sys.path.insert(0, str(runner.REPO / "scripts"))
    import analyze_overlap
    analyze_overlap.main(["a", "--root", str(tmp_path), "--no-plots", "--fix", "siblings=2"])
    assert "8 runs analysed" in capsys.readouterr().out


# ---------------------------------------------------------------- checks + perf
def good_rows(n=4, steps=6, layers=2, k=512, B=64):
    return [dict(step=s, layer=l, n_distinct=min(n, s + 1), jaccard_tok=0.5, jaccard_blk=0.6,
                 union_factor_blk=2.0, implied_overlap_blk=0.67, blocks_per_sibling=k / B + 2,
                 prefix_mass_in_topk=0.8) for s in range(steps) for l in range(layers)]


def good_samples(cfg, P=16500):
    return dict(prefix_tokens=P, samples=["x"] * cfg.siblings,
                questions=[f"q{i}" for i in range(cfg.siblings)] if cfg.workload == "many_questions" else None,
                suffix_tokens=[5] * cfg.siblings if cfg.workload == "many_questions" else None,
                perf=dict(kv_copy_factor=float(cfg.siblings)))


def test_checks_pass_on_sane_run():
    for w in ("best_of_n", "many_questions"):
        cfg = ExperimentConfig(workload=w, siblings=4)
        assert checks.check_run(cfg, good_rows(), good_samples(cfg)) == []


@pytest.mark.parametrize("field,value", [("jaccard_blk", 1.5), ("union_factor_blk", 0.5),
                                         ("union_factor_blk", 9.0), ("prefix_mass_in_topk", float("nan")),
                                         ("blocks_per_sibling", 3.0), ("n_distinct", 7)])
def test_checks_flag_out_of_range(field, value):
    cfg = ExperimentConfig(siblings=4)
    rows = good_rows()
    rows[3][field] = value
    assert [lvl for lvl, _ in checks.check_run(cfg, rows)] == ["error"]


def test_checks_flag_samples_problems():
    cfg = ExperimentConfig(workload="many_questions", siblings=4)
    s = good_samples(cfg)
    s["questions"] = ["same"] * 4
    s["perf"]["kv_copy_factor"] = 1.0
    s["prefix_tokens"] = 300
    msgs = " ".join(m for _, m in checks.check_run(cfg, good_rows(), s))
    assert "distinct questions" in msgs and "copy factor" in msgs and "top-k" in msgs


def test_checks_warn_on_identical_siblings():
    cfg = ExperimentConfig(siblings=4)
    rows = good_rows()
    for r in rows:
        r["n_distinct"] = 1
    assert checks.check_run(cfg, rows) == [("warn", checks.check_run(cfg, rows)[0][1])]


def test_runner_and_analysis_surface_perf(tmp_path):
    spec = small_spec()
    perf = dict(gpu="NVIDIA RTX A5000", peak_alloc_gib=5.0, peak_reserved_gib=6.5, total_gib=23.6,
                kv_prefix_gib=0.5, kv_after_repeat_gib=2.0, kv_copy_factor=4.0, prefill_s=1.2,
                decode_ms_per_step=40.0, run_s=12.0)

    def ex(cmd, log_path, timeout):
        rc = FakeExecutor()(cmd, log_path, timeout)
        a = cmd[2:]
        tag, n = a[a.index("--tag") + 1], int(a[a.index("--siblings") + 1])
        p = runner.SweepPaths(tmp_path, "t")
        p.samples(tag).write_text(json.dumps(dict(prefix_tokens=4200, samples=["x"] * n,
                                                  perf={**perf, "kv_copy_factor": float(n)})))
        return rc

    lines = []
    runner.run_sweep(spec, tmp_path, executor=ex, log=lines.append)
    assert any("peak 6.5 GiB reserved" in l for l in lines)
    st = runner.read_status(runner.SweepPaths(tmp_path, "t"), spec.expand()[0].run_id)
    assert st["perf"]["peak_reserved_gib"] == 6.5
    out = []
    res = analysis.analyze(tmp_path, "t", plots=False, log=out.append)
    assert res["errors"] == 0 and any("peak GPU memory: 6.5 GiB" in l for l in out)
    row = next(csv.DictReader(open(tmp_path / "t/analysis/runs.csv")))
    assert row["peak_reserved_gib"] == "6.5" and row["run_s"] == "12.0"


# ---------------------------------------------------------------- documents + edge metrics
def test_doc_axis_and_per_workload_questions_expand():
    spec = SweepSpec.from_dict(dict(name="d", base=dict(steps=2), grids=[
        dict(seed=[0], doc=[None, "data/docs/x.txt"], workload=["best_of_n"], question=["q?"]),
        dict(seed=[0], doc=[None, "data/docs/x.txt"], workload=["many_questions"], questions_file=["qs.txt"])]))
    cfgs = spec.expand()
    assert len(cfgs) == 4 and [c.doc for c in cfgs] == [None, "data/docs/x.txt"] * 2
    assert all((c.question, c.questions_file) == (("q?", None) if c.workload == "best_of_n" else (None, "qs.txt"))
               for c in cfgs)
    with pytest.raises(ConfigError):   # a question on many_questions is still rejected through the grid
        SweepSpec.from_dict(dict(name="d", grid=dict(workload=["many_questions"], question=["q?"]))).expand()
    with pytest.raises(ConfigError):   # question is not a reference axis
        SweepSpec.from_dict(dict(name="d", grid={}, reference=dict(question="q?")))


def test_run_id_names_document_only_when_set():
    from sibylkv_exp.config import doc_label
    assert doc_label(None) == "asyncio" and doc_label("data/docs/origin_of_species.txt") == "origin_of_species"
    assert doc_label("some dir/a-b.c/") == "a_b"
    plain = ExperimentConfig().run_id
    assert "asyncio" not in plain and plain.count("_") == ExperimentConfig(seed=3).run_id.count("_")
    d = ExperimentConfig(doc="data/docs/pride_and_prejudice.txt").run_id
    assert "_s0_pride_and_prejudice_" in d and all(ch.isalnum() or ch in "._-" for ch in d)


EDGE_ROW = dict(jaccard_blk_mid=0.4, union_factor_blk_mid=2.5, core_frac_blk=0.3, edge_mass=0.2)


def make_doc_sweep(tmp_path, edge=True):
    """2 documents x 2 workloads x n in {2, 4} x 2 seeds; the novel overlaps less than the code."""
    docs = [None, "data/docs/novel.txt"]
    spec = SweepSpec.from_dict(dict(name="docs", base=dict(steps=3), reference=dict(siblings=4), grids=[
        dict(seed=[0, 1], doc=docs, workload=["best_of_n"], siblings=[2, 4]),
        dict(seed=[0, 1], doc=docs, workload=["many_questions"], siblings=[2, 4], questions_file=["q.txt"])]))

    def ex(cmd, log_path, timeout):
        a = cmd[2:]
        tag = a[a.index("--tag") + 1]
        cfg = next(c for c in spec.expand() if c.run_id == tag)
        o = 0.8 if cfg.doc is None else 0.5
        path = runner.SweepPaths(tmp_path, "docs").csv(tag)
        write_fake_csv(path, 3, overlap=o, n=cfg.siblings)
        if edge:  # append the newer columns, mid union factor between 1 and n
            rows = list(csv.DictReader(open(path)))
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]) + list(EDGE_ROW))
                w.writeheader()
                w.writerows({**r, **EDGE_ROW, "union_factor_blk_mid": 1 + (cfg.siblings - 1) * (1 - o) * 1.2}
                            for r in rows)
        return 0

    runner.run_sweep(spec, tmp_path, executor=ex, log=lambda *_: None)
    return spec


def test_analysis_groups_by_document_and_reads_edge_metrics(tmp_path):
    make_doc_sweep(tmp_path)
    records, _ = analysis.load_runs(tmp_path, "docs")
    groups = analysis.aggregate(records)
    assert len(groups) == 8 and all(g["n_seeds"] == 2 for g in groups)
    assert {g["doc"] for g in groups} == {"asyncio", "novel"}
    uf = {(g["doc"], g["workload"], g["siblings"]): g["metrics"] for g in groups}
    assert uf[("asyncio", "best_of_n", 4)]["union_factor_blk"][0] < uf[("novel", "best_of_n", 4)]["union_factor_blk"][0]
    m = uf[("novel", "many_questions", 4)]
    assert m["union_factor_blk_mid"][0] == pytest.approx(1 + 3 * 0.5 * 1.2)
    assert m["core_frac_blk"][0] == pytest.approx(0.3) and m["edge_mass"][0] == pytest.approx(0.2)
    # tokens the union gather loads = union factor x blocks per sibling x block size
    assert m["union_kv_tokens"][0] == pytest.approx(m["union_factor_blk"][0] * 10.0 * 64, rel=1e-6)
    ref = analysis.default_reference(groups, {"siblings": 4})
    assert ref["doc"] == "asyncio" and len(analysis.at_reference(groups, ref)) == 2
    assert analysis.default_reference(groups, {"doc": "data/docs/novel.txt"})["doc"] == "novel"


def test_old_outputs_without_edge_metrics_still_analyse(tmp_path):
    make_doc_sweep(tmp_path, edge=False)
    res = analysis.analyze(tmp_path, "docs", plots=False, log=lambda *_: None)
    assert res["records"] == 16 and res["errors"] == 0
    row = next(csv.DictReader(open(tmp_path / "docs/analysis/summary.csv")))
    assert row["doc"] in ("asyncio", "novel") and row["union_factor_blk_mid_mean"] == "nan"
    assert float(row["union_factor_blk_mean"]) > 1


def test_analyze_writes_document_plot(tmp_path):
    pytest.importorskip("matplotlib")
    make_doc_sweep(tmp_path)
    res = analysis.analyze(tmp_path, "docs", log=lambda *_: None)
    assert "overlap_by_doc.png" in res["files"]
    assert (tmp_path / "docs/analysis/overlap_by_doc.png").stat().st_size > 1000
    sys.path.insert(0, str(runner.REPO / "scripts"))
    import analyze_overlap
    assert analyze_overlap.parse_fix(["doc=novel", "siblings=2"]) == {"doc": "novel", "siblings": 2}


@pytest.mark.parametrize("field,value", [("jaccard_blk_mid", 1.5), ("union_factor_blk_mid", 9.0),
                                         ("core_frac_blk", -0.5), ("edge_mass", float("nan"))])
def test_checks_flag_bad_edge_metrics(field, value):
    cfg = ExperimentConfig(siblings=4)
    rows = [{**r, **EDGE_ROW} for r in good_rows()]
    assert checks.check_run(cfg, rows) == []
    rows[2][field] = value
    assert [lvl for lvl, _ in checks.check_run(cfg, rows)] == ["error"]


def test_measure_overlap_writes_edge_metrics():
    """Source check (no torch here): the CSV row carries every metric the analysis looks for."""
    src = (runner.REPO / "scripts" / "measure_overlap.py").read_text()
    for m in analysis.METRICS:
        assert f"{m}=" in src, m


# ---------------------------------------------------------------- bytes model + replay benchmark
from sibylkv_exp import bench_analysis, kvbytes  # noqa: E402


def test_save_selections_flag_keeps_old_run_ids_and_reaches_cli():
    plain = ExperimentConfig()
    assert ExperimentConfig(save_selections=False).run_id == plain.run_id
    on = ExperimentConfig(save_selections=True)
    assert on.run_id != plain.run_id and on.cli_args("o")[-1] == "--save-selections"
    assert "--save-selections" not in plain.cli_args("o")
    assert ExperimentConfig.from_dict({k: v for k, v in plain.to_dict().items() if k != "save_selections"}) == plain
    assert '"--save-selections"' in (runner.REPO / "scripts" / "measure_overlap.py").read_text()
    with pytest.raises(ConfigError):
        ExperimentConfig(save_selections="yes")


def test_step_bytes_modes_and_limits():
    spec = kvbytes.KVSpec("toy", kv_bytes=1000, index_bytes=10, bandwidth_gbs=1.0)
    b = kvbytes.step_bytes(n=8, prefix=1000, block_size=10, blocks_per_sibling=20, union_factor=2.0, spec=spec)
    assert b["sibyl"]["kv_tokens"] == 400 and b["per_request_sparse"]["kv_tokens"] == 1600
    assert b["hydragen"]["kv_tokens"] == 1000 and b["per_request_dense"]["kv_tokens"] == 8000
    assert b["sibyl"]["index_bytes"] == 1000 * 10 and b["per_request_sparse"]["index_bytes"] == 8 * 1000 * 10
    assert b["hydragen"]["index_bytes"] == 0
    assert b["sibyl"]["total_bytes"] == 400 * 1000 + 10000
    assert b["sibyl"]["time_us"] == pytest.approx(b["sibyl"]["total_bytes"] / 1e3)
    # a union can never exceed the prefix
    big = kvbytes.step_bytes(16, 1000, 10, 80, 3.0, spec)
    assert big["sibyl"]["kv_tokens"] == 1000 and big["per_request_sparse"]["kv_tokens"] == 16 * 800


def test_analysis_writes_kv_bytes(tmp_path):
    make_sweep(tmp_path, OVERLAPS)
    res = analysis.analyze(tmp_path, "a", log=lambda *_: None)
    rows = list(csv.DictReader(open(tmp_path / "a/analysis/kv_bytes.csv")))
    assert len(rows) == 4 * len(kvbytes.SPECS) * len(kvbytes.MODES)
    hyd = [r for r in rows if r["mode"] == "hydragen"]
    assert all(float(r["vs_hydragen"]) == 1.0 for r in hyd)
    pr = [r for r in rows if r["mode"] == "per_request_sparse"]
    assert all(float(r["vs_per_request_sparse"]) == 1.0 for r in pr)
    if "kv_bytes.png" in res["files"]:
        assert (tmp_path / "a/analysis/kv_bytes.png").stat().st_size > 1000


def write_fake_replay(tmp_path, name="b", diff=1e-6, uf_shift=0.0):
    """A finished selections sweep (overlap CSVs) plus the replay CSV bench_decode.py would write."""
    spec = SweepSpec.from_dict(dict(name=name, base=dict(steps=4, save_selections=True),
                                    grid=dict(workload=["best_of_n"], siblings=[2, 4])))
    runner.run_sweep(spec, tmp_path, executor=FakeExecutor(), log=lambda *_: None)
    out = []
    for c in spec.expand():
        n = c.siblings
        uf = 1 + (n - 1) * 0.5  # write_fake_csv layer 0 at overlap 0.5
        base = dict(run=c.run_id, workload=c.workload, doc="", siblings=n, prefix_tokens=16384, topk=512, seed=0,
                    step=1, layer=0, union_tokens=600 * n, uf_blk_orig=uf + uf_shift)
        out += [dict(base, mode="hydragen", block_size=0, attn_ms=2.0, indexer_ms=0.0, tokens_loaded=16384,
                     max_abs_diff=""),
                dict(base, mode="per_request_dense", block_size=0, attn_ms=2.0 * n, indexer_ms=0.0,
                     tokens_loaded=16384 * n, max_abs_diff=""),
                dict(base, mode="per_request_sparse", block_size=1, attn_ms=0.5 * n, indexer_ms=0.1 * n,
                     tokens_loaded=512 * n, max_abs_diff=0.0)]
        out += [dict(base, mode="sibyl", block_size=B, attn_ms=1.0, indexer_ms=0.1, tokens_loaded=B * 100 * n ** 0.5,
                     max_abs_diff=diff) for B in (1, 16, 64)]
    d = runner.SweepPaths(tmp_path, name).dir / "bench"
    d.mkdir(parents=True)
    with open(d / "replay.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return d


def test_bench_analysis_summarises_and_checks(tmp_path):
    d = write_fake_replay(tmp_path)
    lines = []
    res = bench_analysis.analyze(tmp_path, "b", log=lines.append)
    assert res["errors"] == 0 and res["compared"] == 6 and res["uf_diff"] < 1e-9, lines
    rows = list(csv.DictReader(open(d / "bench_summary.csv")))
    assert len(rows) == 2 * 6 and {r["doc"] for r in rows} == {"asyncio"}
    pr = next(r for r in rows if r["mode"] == "per_request_sparse" and r["siblings"] == "4")
    assert float(pr["total_ms"]) == pytest.approx(0.5 * 4 + 0.1 * 4) and float(pr["tokens_loaded"]) == 2048
    spec = kvbytes.SPECS["llama-3.1-8b"]
    assert float(pr["bw_bound_us"]) == pytest.approx(spec.time_us(2048 * spec.kv_bytes + 4 * 16384 * 128), rel=1e-4)
    if "bench_asyncio.png" in res["files"]:
        assert (d / "bench_asyncio.png").stat().st_size > 1000


@pytest.mark.parametrize("kw", [dict(diff=0.5), dict(uf_shift=0.2)])
def test_bench_analysis_flags_mismatches(tmp_path, kw):
    write_fake_replay(tmp_path, **kw)
    assert bench_analysis.analyze(tmp_path, "b", log=lambda *_: None)["errors"] == 1


def test_bench_scripts_wired():
    src = (runner.REPO / "scripts" / "bench_decode.py").read_text()
    assert '"--replay"' in src and "_selections.pt" in src
    sb = (runner.REPO / "scripts" / "umiacs_bench.sbatch").read_text()
    assert "--replay" in sb and "analyze_bench.py" in sb and "rtxa5000" in sb


# ---------------------------------------------------------------- sibling batches, shards, indexer, new sweeps
def test_sibling_batch_keeps_old_run_ids_and_reaches_cli():
    plain = ExperimentConfig()
    assert ExperimentConfig(sibling_batch=0).run_id == plain.run_id
    on = ExperimentConfig(siblings=32, sibling_batch=16)
    assert on.run_id != ExperimentConfig(siblings=32).run_id
    a = on.cli_args("o")
    assert a[a.index("--sibling-batch") + 1] == "16" and "--sibling-batch" not in plain.cli_args("o")
    assert '"--sibling-batch"' in (runner.REPO / "scripts" / "measure_overlap.py").read_text()
    assert ExperimentConfig(sibling_batch=4, save_selections=True).cli_args("o")[-1] == "--save-selections"
    for bad in (-1, 2.5, True):
        with pytest.raises(ConfigError):
            ExperimentConfig(sibling_batch=bad)


def test_checks_expect_kv_copies_per_sibling_batch():
    cfg = ExperimentConfig(siblings=32, sibling_batch=16)
    s = good_samples(cfg)
    s["perf"]["kv_copy_factor"] = 16.0
    assert checks.check_run(cfg, good_rows(n=32), s) == []
    s["perf"]["kv_copy_factor"] = 32.0
    assert "copy factor" in " ".join(m for _, m in checks.check_run(cfg, good_rows(n=32), s))
    big = ExperimentConfig(siblings=4, sibling_batch=16)  # batch larger than the group: one batch of 4
    assert checks.check_run(big, good_rows(), good_samples(big)) == []


def test_new_sweeps_expand_as_documented():
    groups = SweepSpec.load(runner.REPO / "configs" / "sweeps" / "overlap_groups.json").expand()
    assert len(groups) == 36 and {c.siblings for c in groups} == {16, 32, 64}
    assert all(c.sibling_batch == 16 for c in groups)
    llama = SweepSpec.load(runner.REPO / "configs" / "sweeps" / "overlap_llama.json").expand()
    assert len(llama) == 24 and all(c.model == "meta-llama/Llama-3.1-8B-Instruct" and c.save_selections
                                    and c.sibling_batch == 4 for c in llama)
    for smoke in ("overlap_groups_smoke_umiacs", "overlap_llama_smoke"):
        cfgs = SweepSpec.load(runner.REPO / "configs" / "sweeps" / f"{smoke}.json").expand()
        assert len(cfgs) == 2 and all(c.steps <= 8 and c.siblings > c.sibling_batch for c in cfgs)


def test_64_question_bank_supports_64_siblings():
    qs = load_questions(runner.REPO / "data" / "questions" / "general64.txt")
    assert len(qs) == len(set(qs)) == 64
    assert len(set(select_questions(qs, 64, 0))) == 64


def write_fake_shards(d, diff=1e-6, mismatch=0):
    rows = []
    for n in (4, 16):
        for B in (1, 64):
            for dd in (2, 4):
                for layer in range(3):
                    tok = 1000 * n ** 0.5
                    rows.append(dict(run="r", workload="best_of_n", doc="", siblings=n, prefix_tokens=16384, topk=512,
                                     seed=0, step=0, layer=layer, block_size=B, shards=dd, unsharded_ms=2.0,
                                     shard_max_ms=2.0 / dd * 1.5, shard_mean_ms=2.0 / dd, merge_ms=0.05,
                                     tokens_unsharded=round(tok), tokens_max=round(tok / dd * 1.5),
                                     tokens_mean=tok / dd, tokens_total=round(tok) + mismatch,
                                     merge_bytes=n * 32 * 129 * 4, max_abs_diff=diff))
    with open(d / "shards.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_fake_indexer(d):
    rows = [dict(prefix_tokens=L, siblings=n, index_heads=64, index_dim=128, key_bytes=L * 256,
                 batched_ms=0.1 + 0.001 * n, loop_ms=0.1 * n, copies_ms=0.08 * n, topk_ms=0.05,
                 max_abs_diff=0.0) for L in (16384, 65536) for n in (1, 4, 16)]
    rows.append(dict(rows[0], prefix_tokens=131072, siblings=64, batched_ms="nan", loop_ms="nan", copies_ms="nan",
                     topk_ms="nan", max_abs_diff=""))  # out of memory: dropped from the summary
    with open(d / "indexer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_bench_analysis_shards_and_indexer(tmp_path):
    d = write_fake_replay(tmp_path)
    write_fake_shards(d)
    write_fake_indexer(d)
    lines = []
    res = bench_analysis.analyze(tmp_path, "b", log=lines.append)
    assert res["errors"] == 0, lines
    sh = list(csv.DictReader(open(d / "shards_summary.csv")))
    assert len(sh) == 2 * 2 * 2
    g = next(r for r in sh if r["siblings"] == "16" and r["block_size"] == "64" and r["shards"] == "4")
    assert float(g["critical_ms"]) == pytest.approx(2.0 / 4 * 1.5 + 0.05)
    assert float(g["speedup"]) == pytest.approx(2.0 / (2.0 / 4 * 1.5 + 0.05), rel=1e-4)
    assert float(g["imbalance"]) == pytest.approx(1.5, rel=1e-3) and g["token_mismatch"] == "0"
    ix = list(csv.DictReader(open(d / "indexer_summary.csv")))
    assert len(ix) == 6  # the out-of-memory row is dropped
    r = next(r for r in ix if r["prefix_tokens"] == "16384" and r["siblings"] == "16")
    assert float(r["speedup_vs_loop"]) == pytest.approx(1.6 / 0.116, rel=1e-4)
    assert int(r["key_bytes_per_request"]) == 16 * 16384 * 256
    assert {"shards_summary.csv", "indexer_summary.csv"} <= set(res["files"])
    if "shards.png" in res["files"]:
        assert (d / "shards.png").stat().st_size > 1000 and (d / "indexer.png").stat().st_size > 1000


@pytest.mark.parametrize("kw", [dict(diff=0.5), dict(mismatch=64)])
def test_bench_analysis_flags_shard_mismatches(tmp_path, kw):
    write_fake_shards(write_fake_replay(tmp_path), **kw)
    assert bench_analysis.analyze(tmp_path, "b", log=lambda *_: None)["errors"] == 1


def test_bench_scripts_wire_shards_and_indexer():
    src = (runner.REPO / "scripts" / "bench_decode.py").read_text()
    assert '"--shards"' in src and '"--indexer"' in src and "shards.csv" in src and "indexer.csv" in src
    sb = (runner.REPO / "scripts" / "umiacs_bench.sbatch").read_text()
    assert "--shards" in sb and "--indexer" in sb


@pytest.mark.parametrize("value,ok", [(3.9, True), (1.0, True), (4.4, False), (0.5, False), (9.0, False), (float("nan"), False)])
def test_checks_token_union_factor(value, ok):
    cfg = ExperimentConfig(siblings=4)
    rows = [{**r, **EDGE_ROW, "union_factor_tok": 2.5} for r in good_rows()]
    rows[1]["union_factor_tok"] = value
    assert (checks.check_run(cfg, rows) == []) == ok


def test_analysis_reads_token_union_factor(tmp_path):
    assert "union_factor_tok" in analysis.METRICS
    assert "union_factor_tok=" in (runner.REPO / "scripts" / "measure_overlap.py").read_text()


def test_zaratan_scripts_take_teammate_paths_and_bench_is_wired():
    sw = (runner.REPO / "scripts" / "zaratan_sweep.sbatch").read_text()
    assert "${SIBYL_PROJECT:-" in sw and "${SIBYL_HF_HOME:-" in sw
    b = (runner.REPO / "scripts" / "zaratan_bench.sbatch").read_text()
    assert "${SIBYL_PROJECT:-" in b and "--replay" in b and "--shards" in b and "--indexer" in b
    assert "analyze_bench.py" in b and "a100" in b and "venv.tar" in b
