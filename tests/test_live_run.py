"""CPU tests for scripts/live_run.py (plan 2026-12-01-efficiency-scheduler.md, Option A, task L2).

The real group worker needs GPUs; here --worker-cmd substitutes a tiny fake worker that sleeps and writes the
worker JSON, so only the orchestrator's scheduling loop is under test: concurrency never exceeds the pool,
GPU ids never overlap between concurrently running groups, queued groups start when GPUs free up, failures
and does-not-fit groups are recorded, makespan / GPU-seconds and the summary.json schema.
"""
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("live_run", ROOT / "scripts" / "live_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_run"] = mod          # dataclasses look their module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


LR = _load()

FAKE_WORKER = r'''
import argparse, json, os, socket, sys, time
t0 = time.time()
ap = argparse.ArgumentParser()
for k in ("--name", "--kv-dtype", "--out"):
    ap.add_argument(k)
for k in ("--prefix-len", "--siblings", "--steps", "--layers", "--page", "--seed"):
    ap.add_argument(k, type=int)
for k in ("--union-factor", "--budget-frac", "--reserve-gib"):
    ap.add_argument(k, type=float)
a = ap.parse_args()
fail = set(filter(None, os.environ.get("FAKE_FAIL", "").split(",")))
mode = next((m for m in ("exit", "okfalse") if f"{a.name}={m}" in fail), None)
if mode == "exit":
    sys.exit(3)
gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
world = len(gpus.split(","))
setup = 0.03
time.sleep(setup)
step_ms = 2.0 / world + 1.0
time.sleep(a.steps * step_ms / 1000.0)
t1 = time.time()
steps = [step_ms] * a.steps
out = dict(name=a.name, prefix_len=a.prefix_len, siblings=a.siblings, union_factor=a.union_factor,
           kv_dtype=a.kv_dtype, world=world, steps=a.steps, layers=a.layers, step_ms=steps, mean_ms=step_ms,
           p50_ms=step_ms, p95_ms=step_ms, comm_ms_mean=0.25 if world > 1 else 0.0, peak_gib=1.0,
           setup_s=setup, wall_s=t1 - t0, start_ts=t0, end_ts=t1, host=socket.gethostname(), gpus=gpus,
           ok=mode != "okfalse", error="fake failure" if mode == "okfalse" else None)
with open(a.out, "w") as f:
    json.dump(out, f)
'''

# measured fit rows (monotone): 64K fits on 1 GPU; 128K BF16 needs 2 (fp8 fits on 1); 256K BF16 needs 4
# (fp8 does not fit on 1); 512K fits nowhere.
FIT_ROWS = [
    (65536, 32, "bf16", 1, True),
    (131072, 4, "bf16", 1, False), (131072, 32, "bf16", 2, True), (131072, 32, "fp8", 1, True),
    (262144, 4, "bf16", 2, False), (262144, 32, "bf16", 4, True), (262144, 4, "fp8", 1, False),
    (524288, 4, "bf16", 4, False), (524288, 4, "fp8", 1, False),
]


@pytest.fixture
def env(tmp_path):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    fit = tmp_path / "fit.jsonl"
    fit.write_text("".join(json.dumps(dict(prefix_len=L, siblings=n, precision=p, gpus=d, fits=ok)) + "\n"
                           for L, n, p, d, ok in FIT_ROWS))
    return dict(worker=worker, fit=fit, out=tmp_path / "out")


def run(env, workload, policies="ours", extra=(), pool=4):
    argv = ["--cost", "synthetic", "--fit", str(env["fit"]), "--workload", workload, "--pool", str(pool),
            "--policies", policies, "--lam", "0", "--accuracy-ok", "bf16,fp8", "--steps", "20",
            "--outdir", str(env["out"]), "--worker-cmd", f"{sys.executable} {env['worker']}",
            "--poll", "0.01", "--pause-s", "0", "--gpu-ids", "0,1,2,3"[:2 * pool - 1], *extra]
    return LR.main(argv)


def _intervals(pol_summary):
    return [(g["launch_s"], g["end_s"], set(g["gpus"]), g["d"]) for g in pol_summary["groups"]
            if g["status"] == "placed"]


def _check_no_overlap(pol_summary, pool):
    iv = _intervals(pol_summary)
    for i, (s1, e1, g1, _) in enumerate(iv):
        for s2, e2, g2, _ in iv[i + 1:]:
            if s1 < e2 and s2 < e1:                       # ran concurrently
                assert not (g1 & g2), f"GPU ids shared by concurrent groups: {g1} {g2}"
    # concurrency from the orchestrator's timeline
    in_use = 0
    for ev in pol_summary["timeline"]:
        in_use += len(ev["gpus"]) * (1 if ev["event"] == "start" else -1)
        assert 0 <= in_use <= pool
    assert pol_summary["max_gpus_in_use"] <= pool


# ------------------------------------------------------------------ parsing / commands

def test_workload_steps_and_union_factor():
    items = LR.parse_live_workload("65536:4:high,131072:8:2.5:7", default_steps=512,
                                   accuracy_ok={"bf16": True, "fp8": True})
    assert [it.steps for it in items] == [512, 7]
    assert items[0].union_factor == pytest.approx(1 + 0.1 * 3)
    assert items[1].union_factor == pytest.approx(2.5)
    assert items[0].group.prefix_len == 65536 and items[1].group.siblings == 8
    assert all(":" not in it.slug and "/" not in it.slug for it in items)
    assert len({it.slug for it in items}) == 2
    with pytest.raises(ValueError):
        LR.parse_live_workload("65536:4", default_steps=1, accuracy_ok=None)


def test_kv_dtype_mapping():
    assert LR.kv_dtype("bf16") == "bf16"
    assert LR.kv_dtype("fp8") == "fp8_token_head"
    with pytest.raises(ValueError):
        LR.kv_dtype("int4_kc")


def test_build_command_d1_and_torchrun():
    it = LR.parse_live_workload("65536:4:high", default_steps=16, accuracy_ok=None)[0]
    wargs = LR.worker_args(it, "bf16", out="/x/g.json", seed=3, layers=28, page=64, budget_frac=0.03125,
                           reserve_gib=14.2)
    assert wargs[wargs.index("--kv-dtype") + 1] == "bf16" and wargs[wargs.index("--steps") + 1] == "16"
    assert float(wargs[wargs.index("--union-factor") + 1]) == pytest.approx(it.union_factor)
    c1 = LR.build_command(1, wargs, port=29600, python="py", worker="w.py", torchrun="trun")
    assert c1[:2] == ["py", "w.py"] and "trun" not in c1
    c2 = LR.build_command(2, wargs, port=29601, python="py", worker="w.py", torchrun="trun")
    assert c2[0] == "trun"
    assert c2[c2.index("--nproc_per_node") + 1] == "2"
    assert c2[c2.index("--master_port") + 1] == "29601"
    assert c2.index("w.py") > c2.index("--master_port")
    c3 = LR.build_command(4, wargs, port=29602, worker_cmd=["fake", "x"])
    assert c3[:2] == ["fake", "x"] and c3[2:] == wargs


# ------------------------------------------------------------------ scheduling loop (fake worker)

def test_queued_groups_start_when_gpus_free(env):
    # always_split puts every group on all 4 GPUs: they must run one after another
    res = run(env, "65536:4:high:20,65536:8:low:20,65536:16:mid:20", policies="always_split")
    p = res["policies"]["always_split"]
    assert p["groups_placed"] == 3 and p["groups_queued"] == 2 and not p["failures"]
    _check_no_overlap(p, 4)
    iv = sorted(_intervals(p))
    for (s1, e1, *_), (s2, *_rest) in zip(iv, iv[1:]):
        assert s2 >= e1 - 1e-6                            # strictly sequential
    assert all(g["d"] == 4 and g["gpus"] == ["0", "1", "2", "3"] for g in p["groups"])


def test_concurrency_never_exceeds_pool_and_ids_disjoint(env):
    wl = ",".join(["65536:4:high:30"] * 6 + ["131072:8:low:20", "262144:4:high:10"])
    res = run(env, wl, policies="always_one,ours")
    for pol in ("always_one", "ours"):
        p = res["policies"][pol]
        _check_no_overlap(p, 4)
        assert not p["failures"]
    one = res["policies"]["always_one"]
    assert one["max_gpus_in_use"] == 4
    assert one["groups_queued"] >= 2                          # 6 one-GPU groups on a 4-GPU pool
    ours = res["policies"]["ours"]
    ds = {g["name"]: g["d"] for g in ours["groups"]}
    assert ds[ours["groups"][-1]["name"]] == 4                # 256K BF16 needs the whole pool
    # every placed group wrote its JSON under <outdir>/<policy>/<group>.json
    for g in ours["groups"]:
        assert pathlib.Path(g["out"]).parent == env["out"] / "ours"
        assert json.loads(pathlib.Path(g["out"]).read_text())["name"] == g["name"]


def test_lowest_free_gpu_ids_and_cuda_visible_devices(env):
    res = run(env, "65536:4:high:10,65536:4:high:10,65536:4:high:10", policies="always_one")
    p = res["policies"]["always_one"]
    assert sorted(g["gpus"][0] for g in p["groups"]) == ["0", "1", "2"]
    for g in p["groups"]:
        assert json.loads(pathlib.Path(g["out"]).read_text())["gpus"] == ",".join(g["gpus"])


def test_does_not_fit_recorded_and_skipped(env):
    res = run(env, "524288:4:high:10,65536:4:high:10", policies="ours")
    p = res["policies"]["ours"]
    assert p["groups_does_not_fit"] == 1 and p["does_not_fit"] == [p["groups"][0]["name"]]
    assert p["groups"][0]["status"] == "does_not_fit" and p["groups"][0]["gpus"] == []
    assert p["groups_placed"] == 1 and not p["failures"]
    assert not (env["out"] / "ours" / (p["groups"][0]["name"] + ".json")).exists()


def test_worker_failure_recorded_gpus_freed(env, monkeypatch):
    wl = "65536:4:high:10,65536:4:high:10,65536:4:high:10"
    names = [it.slug for it in LR.parse_live_workload(wl, 10, None)]
    monkeypatch.setenv("FAKE_FAIL", f"{names[0]}=exit,{names[1]}=okfalse")
    res = run(env, wl, policies="always_split")
    p = res["policies"]["always_split"]
    fails = {f["name"]: f for f in p["failures"]}
    assert set(fails) == {names[0], names[1]}
    assert fails[names[0]]["returncode"] == 3
    assert fails[names[1]]["returncode"] == 0 and "fake failure" in fails[names[1]]["error"]
    last = p["groups"][2]
    assert last["ok"] and last["status"] == "placed"           # GPUs were freed for the third group
    _check_no_overlap(p, 4)


def test_makespan_and_gpu_seconds(env):
    res = run(env, "65536:4:high:40,131072:8:low:20,65536:16:mid:30", policies="ours")
    p = res["policies"]["ours"]
    outs = [json.loads(pathlib.Path(g["out"]).read_text()) for g in p["groups"]]
    ds = [g["d"] for g in p["groups"]]
    assert p["gpu_seconds"] == pytest.approx(sum(d * o["wall_s"] for d, o in zip(ds, outs)))
    assert p["gpu_seconds_excl_setup"] == pytest.approx(
        sum(d * (o["wall_s"] - o["setup_s"]) for d, o in zip(ds, outs)))
    assert p["gpu_seconds_decode"] == pytest.approx(sum(d * sum(o["step_ms"]) / 1000 for d, o in zip(ds, outs)))
    assert p["gpu_seconds_held"] >= p["gpu_seconds"] * 0.99
    assert p["makespan_s"] == pytest.approx(max(g["end_s"] for g in p["groups"]), abs=1e-6)
    assert p["makespan_s"] >= max(o["wall_s"] for o in outs)
    steps = [s for o in outs for s in o["step_ms"]]
    assert p["mean_step_ms"] == pytest.approx(sum(steps) / len(steps))
    assert p["decode_steps"] == len(steps) == 90


def test_policies_run_sequentially(env):
    res = run(env, "65536:4:high:20,131072:8:low:20", policies="ours,length_rule,always_split",
              extra=("--pause-s", "0.05"))
    pols = res["policies"]
    assert list(pols) == ["ours", "length_rule", "always_split"]
    spans = [(p["started_at"], p["started_at"] + p["makespan_s"]) for p in pols.values()]
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 >= e1


def test_summary_schema_and_predictions(env):
    res = run(env, "65536:4:high:20,131072:8:low:20,262144:4:high:10", policies="ours,always_split")
    on_disk = json.loads((env["out"] / "summary.json").read_text())
    assert on_disk["config"]["pool"] == 4 and on_disk["config"]["policies"] == ["ours", "always_split"]
    assert [w["steps"] for w in on_disk["workload"]] == [20, 20, 10]
    for pol in ("ours", "always_split"):
        p = on_disk["policies"][pol]
        for k in ("makespan_s", "gpu_seconds", "gpu_seconds_excl_setup", "gpu_seconds_held", "gpu_seconds_decode",
                  "mean_step_ms", "p95_step_ms", "comm_ms_mean", "comm_ms_total", "groups_placed",
                  "groups_queued", "groups_does_not_fit", "does_not_fit", "failures", "groups", "timeline",
                  "predicted", "rel_err", "max_gpus_in_use"):
            assert k in p, (pol, k)
        for k in ("mean_step_ms", "p95_step_ms", "gpu_seconds", "makespan_s"):
            assert k in p["predicted"] and k in p["rel_err"]
        # the replay of the same workload with the same cost model / fit
        assert p["predicted"]["groups_not_fitting"] == p["groups_does_not_fit"]
        pr, me = p["predicted"]["gpu_seconds"], p["gpu_seconds_decode"]
        assert p["rel_err"]["gpu_seconds"] == pytest.approx((me - pr) / pr)
        for g in p["groups"]:
            for k in ("name", "prefix_len", "siblings", "union_factor", "steps", "status", "d", "precision",
                      "kv_dtype", "gpus", "pred_ms", "launch_s", "end_s", "wait_s", "returncode", "ok"):
                assert k in g, (pol, k)
    assert res == on_disk


def test_dry_run_prints_plan_launches_nothing(env, capsys):
    res = run(env, "65536:4:high:20,131072:8:low:20,262144:4:high:10,65536:4:high:20",
              policies="ours,always_split", extra=("--dry-run",))
    out = capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES=" in out and "ours" in out and "always_split" in out
    assert not env["out"].exists()
    p = res["policies"]["ours"]
    _check_no_overlap(p, 4)
    ports = [g["port"] for pol in res["policies"].values() for g in pol["groups"] if g.get("port")]
    assert len(ports) == len(set(ports))


def test_dry_run_real_launcher_uses_torchrun(env, capsys):
    argv = ["--cost", "synthetic", "--fit", str(env["fit"]), "--workload", "131072:8:low:20", "--pool", "4",
            "--policies", "length_rule", "--lam", "0", "--accuracy-ok", "bf16", "--outdir", str(env["out"]),
            "--dry-run", "--gpu-ids", "0,1,2,3", "--torchrun", "TRUN"]
    LR.main(argv)
    out = capsys.readouterr().out
    assert "TRUN" in out and "--nproc_per_node 2" in out and "--master_port" in out
    assert "group_worker.py" in out and "CUDA_VISIBLE_DEVICES=0,1" in out
