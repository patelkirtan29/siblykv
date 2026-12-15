"""CPU tests for scripts/scheduler_eval.py: measured ground truth per document, scheduler/policy picks, regret."""
import csv
import importlib.util
import json
import pathlib

import pytest

from sibylkv import quant

ROOT = pathlib.Path(__file__).resolve().parents[1]
P64 = 65536
NL = 28  # Qwen2.5-7B-1M layers


def _load():
    spec = importlib.util.spec_from_file_location("scheduler_eval", ROOT / "scripts" / "scheduler_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load()


@pytest.fixture(autouse=True)
def _restore_bits():
    saved = dict(quant.BYTES_PER_ELEM), dict(quant.EFFECTIVE_BITS)
    yield
    quant.BYTES_PER_ELEM.clear(); quant.BYTES_PER_ELEM.update(saved[0])
    quant.EFFECTIVE_BITS.clear(); quant.EFFECTIVE_BITS.update(saved[1])


KCOLS = ["gpu", "setting", "page", "prefix_len", "siblings", "layer", "select", "method", "graphs", "kv_dtype",
         "select_ms", "attn_ms", "total_ms"]
SCOLS = ["gpu", "world", "setting", "page", "prefix_len", "siblings", "layer", "collective", "method", "kv_dtype",
         "total_ms", "select_ms", "select_comm_ms", "graphs"]


def _csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    return str(path)


def _speed_files(tmp_path, ms, prefix=P64, siblings=4):
    """ms: {(kv_dtype, gpus): per-layer ms}. 1 GPU -> kernels CSV; 2/4 -> sharded CSV (select_ms 0)."""
    krows, srows = [], []
    for (dt, d), v in ms.items():
        for layer in (0, 13, 27):
            base = dict(gpu="Fake", setting="topk_blk@k0.03125_b64", page=64, prefix_len=prefix, siblings=siblings,
                        layer=layer, method="sibyl", kv_dtype=dt, graphs="yes")
            if d == 1:
                krows.append(dict(base, select="pages", select_ms=0.0, attn_ms=v, total_ms=v))
            else:
                srows.append(dict(base, world=d, collective="allgather", total_ms=v, select_ms=0.0,
                                  select_comm_ms=0.0))
    k = _csv(tmp_path / "k.csv", KCOLS, krows)
    s = _csv(tmp_path / "s.csv", SCOLS, srows)
    return k, s


def _memory(tmp_path, entries, prefix=P64, siblings=4):
    """entries: {(precision, gpus): fits bool}."""
    p = tmp_path / "mem.jsonl"
    p.write_text("".join(json.dumps(dict(prefix_len=prefix, siblings=siblings, precision=pr, gpus=d, fits=f,
                                         peak_gib=10.0 if f else None, error=None if f else "OOM")) + "\n"
                         for (pr, d), f in entries.items()))
    return str(p)


def _grid(tmp_path, drops, prefix=P64):
    p = tmp_path / "grid.json"
    p.write_text(json.dumps({str(prefix): {pr: {"needle": 0.969, "needle_drop": v, "seeds": 1}
                                           for pr, v in drops.items()}}))
    return str(p)


def _fit(tmp_path):
    p = tmp_path / "fit.json"
    p.write_text(json.dumps({"gpu": "Fake", "model": "qwen25_7b_1m", "cluster": {}, "grid": {"topk": 2048}}))
    return str(p)


ALL_FIT = {(p, d): True for p in ("bf16", "fp8", "int4_kc") for d in (1, 2, 4)}
DROPS = {"bf16": 0.0, "fp8": 0.0, "int4_kc": 6.3}


def _run(tmp_path, ms, mem=None, drops=None, extra=()):
    k, s = _speed_files(tmp_path, ms)
    argv = ["--kernels", k, "--sharded", s, "--fit-mem", _memory(tmp_path, ALL_FIT if mem is None else mem),
            "--accuracy-grid", _grid(tmp_path, DROPS if drops is None else drops), "--fit", _fit(tmp_path),
            "--cluster", "a5000x4", "--budget", "1.0", "--out", str(tmp_path / "eval.json"), *extra]
    return E.main(argv)


def _doc(res):
    assert len(res["documents"]) == 1
    return res["documents"][0]


def _opt(doc, p, d):
    return next(o for o in doc["options"] if o["precision"] == p and o["gpus"] == d)


UNIFORM = {(dt, d): 1.0 for dt in ("bf16", "fp8_token_head") for d in (1, 2, 4)}


def test_ground_truth_values(tmp_path):
    ms = dict(UNIFORM)
    ms[("bf16", 2)] = 0.5
    res = _run(tmp_path, ms)
    doc = _doc(res)
    o = _opt(doc, "bf16", 2)
    assert o["fits"] is True and o["ms_per_step"] == pytest.approx(0.5 * NL)
    assert o["gpu_ms_per_step"] == pytest.approx(0.5 * NL * 2)
    assert o["accuracy_drop"] == 0.0 and not o["speed_estimated"]
    assert o["speed_kv_dtype"] == "bf16"
    assert _opt(doc, "fp8", 1)["speed_kv_dtype"] == "fp8_token_head"
    # latency best: bf16 on 2 GPUs (14 ms); gpu_time best: bf16 1 GPU (28) ties bf16 2 GPU (28) -> fewer GPUs
    assert (doc["best"]["latency"]["precision"], doc["best"]["latency"]["gpus"]) == ("bf16", 2)
    assert (doc["best"]["gpu_time"]["precision"], doc["best"]["gpu_time"]["gpus"]) == ("bf16", 1)


def test_fp8_prefers_token_head_rows(tmp_path):
    ms = dict(UNIFORM)
    ms[("fp8", 1)] = 9.0  # plain fp8 rows present too, but fp8_token_head is preferred
    doc = _doc(_run(tmp_path, ms))
    o = _opt(doc, "fp8", 1)
    assert o["speed_kv_dtype"] == "fp8_token_head" and o["ms_per_step"] == pytest.approx(NL)


def test_regret_zero_when_scheduler_picks_best(tmp_path):
    res = _run(tmp_path, UNIFORM)
    for obj in ("latency", "gpu_time"):
        pick = _doc(res)["picks"][obj]["scheduler"]
        assert pick["precision"] is not None, pick
        ms = dict(UNIFORM)
        dt = {"bf16": "bf16", "fp8": "fp8_token_head"}[pick["precision"]]
        ms[(dt, pick["gpus"])] = 0.01  # make the scheduler's pick the clear measured winner
        res2 = _run(tmp_path, ms)
        p2 = _doc(res2)["picks"][obj]["scheduler"]
        assert (p2["precision"], p2["gpus"]) == (pick["precision"], pick["gpus"])
        assert p2["regret"] == pytest.approx(0.0) and p2["exact_best"] and p2["mistakes"] == []
        s = res2["summary"][obj]["scheduler"]
        assert s["mean_regret"] == pytest.approx(0.0) and s["worst_regret"] == pytest.approx(0.0)
        assert s["exact_best"] == 1 and s["mistakes"] == 0


def test_regret_definition(tmp_path):
    ms = dict(UNIFORM)
    ms[("bf16", 4)] = 0.25   # latency best: 7 ms; always-split-bf16 picks it
    ms[("bf16", 1)] = 0.5    # always-1gpu picks bf16 on 1 GPU: 14 ms -> latency regret 14/7 - 1 = 1
    res = _run(tmp_path, ms)
    doc = _doc(res)
    one = doc["picks"]["latency"]["always-1gpu"]
    assert (one["precision"], one["gpus"]) == ("bf16", 1)
    assert one["regret"] == pytest.approx(1.0) and not one["exact_best"]
    split = doc["picks"]["latency"]["always-split-bf16"]
    assert (split["precision"], split["gpus"]) == ("bf16", 4) and split["regret"] == pytest.approx(0.0)
    # gpu_time: bf16x4 = 28, bf16x1 = 14 -> best bf16x1, always-split regret 1
    assert doc["picks"]["gpu_time"]["always-split-bf16"]["regret"] == pytest.approx(1.0)


def test_policy_pick_that_does_not_fit_is_a_mistake(tmp_path):
    mem = dict(ALL_FIT)
    mem[("bf16", 1)] = False   # the model thinks 64K bf16 fits one A5000; the measurement says it does not
    res = _run(tmp_path, UNIFORM, mem=mem)
    doc = _doc(res)
    assert _opt(doc, "bf16", 1)["fits"] is False
    pick = doc["picks"]["latency"]["always-1gpu"]
    assert (pick["precision"], pick["gpus"]) == ("bf16", 1)
    assert "does_not_fit" in pick["mistakes"] and pick["regret"] is None
    s = res["summary"]["latency"]["always-1gpu"]
    assert s["mistakes"] == 1 and s["measured_not_fit"] == 1
    # the best option never is one that does not fit
    assert (doc["best"]["gpu_time"]["precision"], doc["best"]["gpu_time"]["gpus"]) != ("bf16", 1)


def test_budget_violation_counted(tmp_path):
    res = _run(tmp_path, UNIFORM)
    doc = _doc(res)
    pick = doc["picks"]["latency"]["uniform-int4"]
    assert pick["precision"] == "int4_kc"
    assert "over_budget" in pick["mistakes"] and pick["regret"] is None
    assert res["summary"]["latency"]["uniform-int4"]["over_budget"] == 1
    assert res["summary"]["latency"]["uniform-int4"]["mistakes"] == 1
    # int4 is never the best option at a 6.3-point drop with a 1-point budget
    assert all(b["precision"] != "int4_kc" for b in doc["best"].values())


def test_int4_speed_estimated_from_fp8_and_flagged(tmp_path):
    res = _run(tmp_path, UNIFORM, extra=["--bits", "fp8:9.08,int4_kc:5.56"])
    doc = _doc(res)
    o = _opt(doc, "int4_kc", 1)
    assert o["speed_estimated"] is True and "speed_estimated_from_fp8" in o["flags"]
    assert o["ms_per_step"] == pytest.approx(NL * 5.56 / 9.08)
    assert o["gpu_ms_per_step"] == pytest.approx(NL * 5.56 / 9.08)
    assert _opt(doc, "fp8", 1)["speed_estimated"] is False
    # without fp8 rows there is nothing to estimate from: unknown, not zero
    ms = {k: v for k, v in UNIFORM.items() if k[0] != "fp8_token_head"}
    doc2 = _doc(_run(tmp_path, ms))
    o2 = _opt(doc2, "int4_kc", 1)
    assert o2["ms_per_step"] is None and "speed_missing" in o2["flags"]
    assert _opt(doc2, "fp8", 2)["ms_per_step"] is None


def test_missing_memory_rows_are_unknown(tmp_path, capsys):
    mem = {k: v for k, v in ALL_FIT.items() if k != ("bf16", 4)}
    ms = dict(UNIFORM)
    ms[("bf16", 4)] = 0.01  # fastest, but its fit is unmeasured -> cannot be the best
    res = _run(tmp_path, ms, mem=mem)
    doc = _doc(res)
    o = _opt(doc, "bf16", 4)
    assert o["fits"] is None and "fit_unknown" in o["flags"] and o["peak_gib"] is None
    assert (doc["best"]["latency"]["precision"], doc["best"]["latency"]["gpus"]) != ("bf16", 4)
    pick = doc["picks"]["latency"]["always-split-bf16"]
    assert (pick["precision"], pick["gpus"]) == ("bf16", 4)
    assert pick["mistakes"] == [] and pick["regret"] is None and "fit_unknown" in pick["notes"]
    assert res["summary"]["latency"]["always-split-bf16"]["unknown"] == 1
    assert "unknown" in capsys.readouterr().out


def _mem_rows(tmp_path, rows, prefix=P64, siblings=4):
    """Memory JSONL from explicit rows (defaults filled in); the measured fields of fit_<gpu>.jsonl rows."""
    p = tmp_path / "mem.jsonl"
    p.write_text("".join(json.dumps(dict(dict(prefix_len=prefix, siblings=siblings, peak_gib=10.0, error=None),
                                         **r)) + "\n" for r in rows))
    return str(p)


def _run_mem(tmp_path, rows):
    k, s = _speed_files(tmp_path, UNIFORM)
    return _doc(E.main(["--kernels", k, "--sharded", s, "--fit-mem", _mem_rows(tmp_path, rows),
                        "--accuracy-grid", _grid(tmp_path, DROPS), "--fit", _fit(tmp_path),
                        "--out", str(tmp_path / "e.json")]))


def test_fit_prefers_quant_prefill_rows_for_quantized_precisions(tmp_path):
    doc = _run_mem(tmp_path, [
        dict(precision="bf16", gpus=1, fits=True, peak_gib=19.4, prefix_store_gib=3.5, decode_peak_gib=18.4),
        # fp8: a bf16-prefill row that does not fit and a quant-prefill row that does -> the quant row wins
        dict(precision="fp8", gpus=1, fits=False, peak_gib=None, error="OOM"),
        dict(precision="fp8", gpus=1, fits=True, peak_gib=12.0, prefill="quant", prefix_store_gib=1.99,
             decode_peak_gib=11.0),
        # int4_kc: only bf16-prefill rows (one explicit, one with the field absent) -> used, flagged
        dict(precision="int4_kc", gpus=1, fits=True, peak_gib=19.4, prefill="bf16", prefix_store_gib=1.28,
             decode_peak_gib=16.2),
        dict(precision="int4_kc", gpus=2, fits=True, peak_gib=11.0)])
    bf = _opt(doc, "bf16", 1)
    assert bf["fits"] is True and bf["prefill"] == "bf16" and bf["bf16_prefill"] is False
    assert bf["prefix_store_gib"] == 3.5 and bf["decode_peak_gib"] == 18.4
    f8 = _opt(doc, "fp8", 1)
    assert f8["fits"] is True and f8["peak_gib"] == 12.0 and f8["prefill"] == "quant"
    assert f8["bf16_prefill"] is False and "bf16_prefill" not in f8["flags"]
    assert f8["prefix_store_gib"] == 1.99 and f8["decode_peak_gib"] == 11.0
    i4 = _opt(doc, "int4_kc", 1)
    assert i4["fits"] is True and i4["prefill"] == "bf16" and i4["bf16_prefill"] is True
    assert "bf16_prefill" in i4["flags"] and i4["prefix_store_gib"] == 1.28
    i42 = _opt(doc, "int4_kc", 2)
    assert i42["prefill"] == "bf16" and i42["bf16_prefill"] is True
    assert i42["prefix_store_gib"] is None and i42["decode_peak_gib"] is None
    none = _opt(doc, "fp8", 4)
    assert none["fits"] is None and none["prefill"] is None and none["bf16_prefill"] is False


def test_fit_quant_prefill_rows_only_count_for_their_document(tmp_path):
    # a quant-prefill fp8 row on 2 GPUs does not stop the 1-GPU option from falling back to its bf16-prefill row
    doc = _run_mem(tmp_path, [
        dict(precision="fp8", gpus=1, fits=True, peak_gib=17.0),
        dict(precision="fp8", gpus=2, fits=True, peak_gib=9.0, prefill="quant")])
    assert _opt(doc, "fp8", 1)["prefill"] == "bf16" and _opt(doc, "fp8", 1)["peak_gib"] == 17.0
    assert _opt(doc, "fp8", 2)["prefill"] == "quant"


def test_accuracy_from_nearest_prefix_is_flagged(tmp_path):
    k, s = _speed_files(tmp_path, UNIFORM, prefix=131072)
    res = E.main(["--kernels", k, "--sharded", s, "--fit-mem", _memory(tmp_path, ALL_FIT, prefix=131072),
                  "--accuracy-grid", _grid(tmp_path, DROPS, prefix=P64), "--fit", _fit(tmp_path),
                  "--out", str(tmp_path / "e.json")])
    o = _opt(_doc(res), "fp8", 1)
    assert o["accuracy_drop"] == 0.0 and o["accuracy_prefix_len"] == P64 and "accuracy_nearest_prefix" in o["flags"]


def test_tie_break_fewer_gpus_then_higher_precision():
    def opt(p, d, ms):
        return dict(precision=p, gpus=d, fits=True, accuracy_drop=0.0, ms_per_step=ms, gpu_ms_per_step=ms * d)
    opts = [opt("fp8", 1, 2.0), opt("bf16", 2, 1.0), opt("bf16", 1, 2.0), opt("int4_kc", 1, 2.0)]
    b = E.best_option(opts, "gpu_time", budget=1.0)     # all four cost 2 GPU-ms
    assert (b["precision"], b["gpus"]) == ("bf16", 1)
    b = E.best_option(opts[:2] + opts[3:], "gpu_time", budget=1.0)
    assert (b["precision"], b["gpus"]) == ("fp8", 1)    # fp8 has more bits than int4
    b = E.best_option([opt("fp8", 2, 1.0), opt("bf16", 4, 1.0)], "latency", budget=1.0)
    assert (b["precision"], b["gpus"]) == ("fp8", 2)    # fewer GPUs beats higher precision
    assert E.best_option([dict(opt("bf16", 1, 1.0), fits=None)], "latency", budget=1.0) is None


def test_sharded_ms_adds_selection_and_flags_when_absent(tmp_path):
    srows = [dict(gpu="F", world=2, page=64, prefix_len=P64, siblings=4, layer=0, collective="allgather",
                  total_ms=0.5, select_ms=0.1, select_comm_ms=0.2),
             dict(gpu="F", world=4, page=64, prefix_len=P64, siblings=4, layer=0, collective="allgather",
                  total_ms=0.5, select_ms="", select_comm_ms="")]
    s = _csv(tmp_path / "s.csv", ["gpu", "world", "page", "prefix_len", "siblings", "layer", "collective",
                                  "total_ms", "select_ms", "select_comm_ms"], srows)
    rows = E.read_speed([], [s])
    assert {r["gpus"]: r["ms"] for r in rows} == {2: pytest.approx(0.8), 4: pytest.approx(0.5)}
    assert all(r["method"] == "sibyl" and r["kv_dtype"] == "bf16" for r in rows)  # pre-S1 CSV defaults
    assert [r["has_select"] for r in sorted(rows, key=lambda r: r["gpus"])] == [True, False]


def test_smoke_real_results(tmp_path, capsys):
    """Real speed CSVs + the 256K fit; memory and accuracy grid hand-made from measured numbers:
    256K bf16 does not fit on 2 A5000s, fits on 4 (16.7 GiB/GPU); 128K bf16 fits on 2 (14.9 GiB);
    64K topk_blk accuracy bf16 0.969, fp8 0.969, int4_kc 0.906."""
    kern = sorted(str(p) for p in (ROOT / "results" / "bench_kernels").glob("a5000_*k_shared_graphs_*.csv"))
    shard = [str(ROOT / "results" / "bench_sharded" / "a5000_256k_fused_graphs_pages.csv")]
    fit = ROOT / "results" / "scheduler" / "fit_a5000_256k.json"
    if not kern or not pathlib.Path(shard[0]).exists() or not fit.exists():
        pytest.skip("real results files not present")
    mem = tmp_path / "fit_a5000.jsonl"
    mem.write_text("".join(json.dumps(r) + "\n" for r in [
        dict(prefix_len=262144, siblings=4, precision="bf16", gpus=2, fits=False, peak_gib=None, error="OOM"),
        dict(prefix_len=262144, siblings=4, precision="bf16", gpus=4, fits=True, peak_gib=16.7, error=None),
        dict(prefix_len=131072, siblings=4, precision="bf16", gpus=2, fits=True, peak_gib=14.9, error=None)]))
    grid = tmp_path / "accuracy_grid_a5000.json"
    grid.write_text(json.dumps({"65536": {"bf16": {"needle": 0.969, "needle_drop": 0.0, "seeds": 1},
                                          "fp8": {"needle": 0.969, "needle_drop": 0.0, "seeds": 1},
                                          "int4_kc": {"needle": 0.906, "needle_drop": 6.3, "seeds": 1}}}))
    for method in ("sibyl", "sibyl_fi_union"):
        out = tmp_path / f"eval_{method}.json"
        res = E.main(["--kernels", *kern, "--sharded", *shard, "--fit-mem", str(mem), "--accuracy-grid", str(grid),
                      "--fit", str(fit), "--cluster", "a5000x4", "--budget", "1.0", "--method", method,
                      "--bits", "fp8:9.08,int4_kc:5.56", "--page", "64", "--where", "graphs=yes", "--out", str(out)])
        assert json.loads(out.read_text())["method"] == method
        docs = {(d["prefix_len"], d["siblings"]): d for d in res["documents"]}
        assert (260043, 4) in docs and (131115, 16) in docs
        d256 = docs[(260043, 4)]
        assert _opt(d256, "bf16", 2)["fits"] is False and _opt(d256, "bf16", 4)["fits"] is True
        assert _opt(d256, "bf16", 4)["peak_gib"] == 16.7
        assert _opt(d256, "fp8", 1)["fits"] is None                       # not measured -> unknown
        assert all("accuracy_nearest_prefix" in o["flags"] for o in d256["options"] if o["precision"] != "bf16")
        assert _opt(d256, "bf16", 4)["ms_per_step"] is None               # no 4-GPU speed rows yet
        if method == "sibyl":
            assert _opt(d256, "bf16", 1)["ms_per_step"] is not None
            assert _opt(d256, "bf16", 2)["ms_per_step"] is not None       # 2-GPU sharded rows (pre-S1: sibyl)
            assert _opt(d256, "fp8", 1)["ms_per_step"] is None            # Triton sibyl has no fp8 rows
        else:
            assert _opt(d256, "fp8", 1)["speed_kv_dtype"] == "fp8_token_head"
            assert _opt(d256, "int4_kc", 1)["speed_estimated"] is True
        for obj in ("latency", "gpu_time"):
            assert set(res["summary"][obj]) == {"scheduler", "always-1gpu", "always-split-bf16", "uniform-fp8",
                                                "uniform-int4"}
    text = capsys.readouterr().out
    assert "summary" in text and "unknown" in text
