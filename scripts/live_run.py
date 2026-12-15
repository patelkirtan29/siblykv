"""Live attention-level run: launch the scheduler's placements as real concurrent processes on a GPU pool.

  python scripts/live_run.py --cost results/scheduler/cost_a5000_xover.json --fit results/scheduler/fit_a5000.jsonl \\
      --workload "65536:4:high,131072:32:low,262144:16:mid" --pool 4 --policies ours,length_rule,always_split \\
      --lam 0 --accuracy-ok bf16,fp8 --steps 512 --outdir results/live/a5000_mix8 [--dry-run]

Plan 2026-12-01-efficiency-scheduler.md, Option A, task L2. Per policy (run one after another, --pause-s apart),
event-driven: all groups arrive at t=0 in the listed order; sibylkv.placement.place(..., policy=, free_gpus=)
places the pending groups on the GPUs free now; each placed group starts as its own process on the lowest
free GPU ids (CUDA_VISIBLE_DEVICES), d = 1 as `python scripts/group_worker.py ...`, d > 1 under torchrun
(--nproc_per_node d, a --master_port unique per launch). The loop polls every --poll s; when a group exits
its GPUs are freed and the queued groups are placed again. A DOES_NOT_FIT group is recorded and skipped; a
worker that exits non-zero or reports ok=false is recorded as a failure, its GPUs freed, and the run goes on.
No migration. Precision fp8 runs as kv_dtype fp8_token_head.

Workload items are prefix_len:siblings:overlap[:steps] (scripts/replay_workload.py's format; overlap
low|mid|high or a numeric union factor); items without steps decode --steps tokens.

Writes <outdir>/<policy>/<group>.json (worker output), <group>.log (its stdout/stderr) and <outdir>/summary.json:
per policy the measured makespan, GPU-seconds (sum of d x worker wall_s; also excluding setup_s, decode-only
from step_ms, and as held by the orchestrator from launch to exit), mean/p95 step ms, comm ms, groups placed /
queued / does_not_fit, failures, a launch timeline; plus scripts/replay_workload.py's prediction for the same
workload, cost model, fit and policy (no moves), and the relative error measured vs predicted. The replay's
GPU-seconds and makespan cover decode steps only, so rel_err.gpu_seconds compares against gpu_seconds_decode
and rel_err.makespan_s includes process start-up and setup in the measured value.

--worker-cmd "CMD ..." replaces both launchers (the worker arguments are appended; CUDA_VISIBLE_DEVICES and
MASTER_PORT are set) so the loop can be tested on CPU with a fake worker. --dry-run launches nothing and
writes nothing: it plays the schedule with each group lasting its predicted steps x ms and prints the plan.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import replay_workload as RW  # noqa: E402
from sibylkv.placement import (DOES_NOT_FIT, POLICIES, PRECISION_ORDER, QUEUED, MeasuredCost,  # noqa: E402
                               fits_from_measured, place)

KV_DTYPE = {"bf16": "bf16", "fp8": "fp8_token_head"}   # placement precision -> group_worker --kv-dtype
DEFAULT_PORT_BASE = 29600


# --------------------------------------------------------------------------- workload

@dataclass(frozen=True)
class Item:
    index: int
    slug: str            # file-safe group name (also the placement Group.name and the worker --name)
    group: object        # sibylkv.placement.Group
    overlap: str
    union_factor: float
    steps: int


def union_factor(siblings: int, overlap: str) -> float:
    """Union pages / one sibling's selected pages, as replay_workload.make_group computes it."""
    if overlap in RW.OVERLAP_UNION:
        return 1 + RW.OVERLAP_UNION[overlap] * (siblings - 1)
    return float(overlap)


def parse_live_workload(s: str, default_steps: int, accuracy_ok=None) -> list[Item]:
    tokens = [x.strip() for x in s.split(",") if x.strip()]
    for t in tokens:
        if len(t.split(":")) not in (3, 4):
            raise ValueError(f"workload item {t!r}: expected prefix_len:siblings:overlap[:steps]")
    normalized = ",".join(t if len(t.split(":")) == 4 else f"{t}:{default_steps}" for t in tokens)
    out = []
    for i, ((g, steps), tok) in enumerate(zip(RW.parse_workload(normalized, accuracy_ok), tokens)):
        ov = tok.split(":")[2]
        slug = f"g{i}_{g.prefix_len}x{g.siblings}_{ov}"
        out.append(Item(i, slug, dataclasses.replace(g, name=slug), ov, union_factor(g.siblings, ov), steps))
    return out


def kv_dtype(precision: str) -> str:
    if precision not in KV_DTYPE:
        raise ValueError(f"precision {precision!r} has no group_worker kv_dtype (supported: {sorted(KV_DTYPE)})")
    return KV_DTYPE[precision]


# --------------------------------------------------------------------------- commands

def worker_args(it: Item, precision: str, out, seed: int, layers: int, page: int, budget_frac: float,
                reserve_gib: float) -> list[str]:
    return ["--name", it.slug, "--prefix-len", str(it.group.prefix_len), "--siblings", str(it.group.siblings),
            "--union-factor", f"{it.union_factor:.6g}", "--kv-dtype", kv_dtype(precision),
            "--steps", str(it.steps), "--layers", str(layers), "--page", str(page), "--budget-frac", str(budget_frac),
            "--reserve-gib", str(reserve_gib), "--seed", str(seed), "--out", str(out)]


def build_command(d: int, wargs: list[str], port: int | None = None, *, python: str = sys.executable,
                  worker: str = str(HERE / "group_worker.py"), torchrun: str = "torchrun",
                  worker_cmd: list[str] | None = None) -> list[str]:
    if worker_cmd:
        return list(worker_cmd) + list(wargs)
    if d == 1:
        return [python, worker] + list(wargs)
    return [torchrun, "--nnodes", "1", "--nproc_per_node", str(d), "--master_addr", "127.0.0.1",
            "--master_port", str(port), worker] + list(wargs)


def default_torchrun() -> str:
    p = pathlib.Path(sys.executable).with_name("torchrun")
    return str(p) if p.exists() else "torchrun"


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class Ports:
    """A master port unique per launch in this invocation (skipping ports already bound on this host)."""

    def __init__(self, base: int, check: bool = True):
        self.next, self.check = base, check

    def take(self) -> int:
        while self.check and not _port_free(self.next):
            self.next += 1
        self.next += 1
        return self.next - 1


# --------------------------------------------------------------------------- launchers

@dataclass
class Job:
    item: Item
    d: int
    precision: str
    pred_ms: float | None
    gpus: list
    port: int | None
    cmd: list
    out: pathlib.Path
    log: pathlib.Path
    launch_s: float = 0.0
    handle: object = None


class RealLauncher:
    dry = False

    def __init__(self, poll: float, timeout_s: float = 0.0):
        self.poll_s, self.timeout_s = poll, timeout_s
        self.t0 = time.monotonic()

    def reset(self):
        self.t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self.t0

    def start(self, job: Job):
        job.out.parent.mkdir(parents=True, exist_ok=True)
        job.out.unlink(missing_ok=True)                 # never read a stale result
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(job.gpus))
        if job.port is not None:
            env["MASTER_PORT"] = str(job.port)
        logf = open(job.log, "w")
        try:
            job.handle = (subprocess.Popen(job.cmd, env=env, stdout=logf, stderr=subprocess.STDOUT), logf)
        except OSError:
            logf.close()
            raise

    def poll(self, job: Job):
        proc, logf = job.handle
        rc = proc.poll()
        if rc is None and self.timeout_s and self.now() - job.launch_s > self.timeout_s:
            proc.kill()
            rc = proc.wait()
            logf.write(f"\n[live_run] killed after --timeout-s {self.timeout_s}\n")
        if rc is not None:
            logf.close()
        return rc

    def result(self, job: Job, rc: int):
        try:
            data = json.loads(job.out.read_text())
        except (OSError, ValueError):
            return None, f"no worker output (exit code {rc}); see {job.log}"
        return data, None

    def wait(self, running):
        time.sleep(self.poll_s)

    def pause(self, s: float):
        if s > 0:
            time.sleep(s)

    def kill_all(self, running):
        for job in running:
            proc, logf = job.handle
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            logf.close()


class DryLauncher:
    """Plays the schedule on a virtual clock: a group lasts steps x its predicted ms/step. Launches nothing."""
    dry = True

    def __init__(self):
        self.clock = 0.0

    def reset(self):
        self.clock = 0.0

    def now(self) -> float:
        return self.clock

    def start(self, job: Job):
        job.handle = self.clock + (job.pred_ms or 0.0) * job.item.steps / 1000.0

    def poll(self, job: Job):
        return 0 if self.clock >= job.handle - 1e-12 else None

    def result(self, job: Job, rc: int):
        return None, None

    def wait(self, running):
        self.clock = max(self.clock, min(j.handle for j in running))

    def pause(self, s: float):
        pass

    def kill_all(self, running):
        pass


# --------------------------------------------------------------------------- one policy

@dataclass
class Ctx:
    items: list
    pool: int
    gpu_ids: list
    cost: object
    fits: object
    lam: float
    tpot: float | None
    measured: object
    outdir: pathlib.Path
    ports: Ports
    seed: int
    layers: int
    page: int
    budget_frac: float
    reserve_gib: float
    python: str
    worker: str
    torchrun: str
    worker_cmd: list | None


def _group_record(it: Item) -> dict:
    g = it.group
    return dict(name=it.slug, prefix_len=g.prefix_len, siblings=g.siblings, overlap=it.overlap,
                union_factor=it.union_factor, union_pages=g.union_pages, steps=it.steps, status=None, queued=False,
                reason="", d=0, precision=None, kv_dtype=None, gpus=[], port=None, pred_ms=None, launch_s=None,
                end_s=None, wait_s=None, held_s=None, returncode=None, ok=None, error=None, out=None, log=None,
                cmd=None, mean_ms=None, p95_ms=None, wall_s=None, setup_s=None, comm_ms_mean=None, peak_gib=None)


def _fmt_t(t):
    return f"[{t:8.2f}s]"


def run_policy(policy: str, ctx: Ctx, launcher) -> dict:
    launcher.reset()
    started_at = time.time()
    recs = {it.slug: _group_record(it) for it in ctx.items}
    order = {gid: i for i, gid in enumerate(ctx.gpu_ids)}
    free = list(ctx.gpu_ids[:ctx.pool])
    pending = list(ctx.items)
    running: list[Job] = []
    results: dict = {}
    timeline, in_use, max_in_use = [], 0, 0
    pdir = ctx.outdir / policy
    measured = ctx.measured if ctx.measured is not None else ctx.cost

    def launch(it: Item, a):
        nonlocal free, in_use, max_in_use
        r = recs[it.slug]
        r.update(d=a.d, precision=a.precision, pred_ms=a.pred_ms, reason=a.reason)
        try:
            wargs = worker_args(it, a.precision, pdir / f"{it.slug}.json", ctx.seed + it.index, ctx.layers,
                                ctx.page, ctx.budget_frac, ctx.reserve_gib)
        except ValueError as e:
            r.update(status="not_launched", ok=False, error=str(e))
            print(f"{_fmt_t(launcher.now())} {policy}: NOT LAUNCHED {it.slug}: {e}")
            return
        gpus, free = free[:a.d], free[a.d:]
        port = ctx.ports.take() if a.d > 1 else None
        cmd = build_command(a.d, wargs, port, python=ctx.python, worker=ctx.worker, torchrun=ctx.torchrun,
                            worker_cmd=ctx.worker_cmd)
        job = Job(it, a.d, a.precision, a.pred_ms, gpus, port, cmd, pdir / f"{it.slug}.json",
                  pdir / f"{it.slug}.log", launch_s=launcher.now())
        r.update(status="placed", kv_dtype=kv_dtype(a.precision), gpus=list(gpus), port=port,
                 launch_s=job.launch_s, wait_s=job.launch_s, out=str(job.out), log=str(job.log), cmd=cmd)
        try:
            launcher.start(job)
        except OSError as e:
            free = sorted(free + gpus, key=order.get)
            r.update(status="not_launched", ok=False, error=f"launch failed: {e}", end_s=job.launch_s)
            print(f"{_fmt_t(job.launch_s)} {policy}: LAUNCH FAILED {it.slug}: {e}")
            return
        running.append(job)
        in_use += a.d
        max_in_use = max(max_in_use, in_use)
        timeline.append(dict(t=job.launch_s, event="start", name=it.slug, gpus=list(gpus)))
        pred = "-" if a.pred_ms is None else f"{a.pred_ms:.2f}"
        print(f"{_fmt_t(job.launch_s)} {policy}: start {it.slug} d={a.d} {a.precision} gpus={','.join(gpus)} "
              f"pred {pred} ms/step x {it.steps}")
        if launcher.dry:
            print(f"    CUDA_VISIBLE_DEVICES={','.join(gpus)} {shlex.join(cmd)}")

    def finish(job: Job, rc: int):
        nonlocal free, in_use
        end = launcher.now()
        running.remove(job)
        free = sorted(free + job.gpus, key=order.get)
        in_use -= job.d
        timeline.append(dict(t=end, event="end", name=job.item.slug, gpus=list(job.gpus)))
        r = recs[job.item.slug]
        r.update(end_s=end, held_s=end - job.launch_s, returncode=rc)
        if launcher.dry:
            r.update(ok=None)
            return
        data, err = launcher.result(job, rc)
        if data is not None:
            results[job.item.slug] = data
            for k in ("mean_ms", "p95_ms", "wall_s", "setup_s", "comm_ms_mean", "peak_gib"):
                r[k] = data.get(k)
        ok = rc == 0 and data is not None and bool(data.get("ok", True))
        if not ok and err is None:
            err = (data or {}).get("error") or f"exit code {rc}"
        r.update(ok=ok, error=None if ok else str(err))
        print(f"{_fmt_t(end)} {policy}: end   {job.item.slug} rc={rc} ok={ok}"
              + ("" if ok else f" error={r['error']}"))

    try:
        while pending or running:
            if pending:
                out = place([it.group for it in pending], ctx.pool, ctx.cost, ctx.fits, lam=ctx.lam,
                            tpot_ms=ctx.tpot, policy=policy, measured=measured, free_gpus=len(free))
                still = []
                for it, a in zip(pending, out):
                    if a.status == DOES_NOT_FIT:
                        recs[it.slug].update(status=DOES_NOT_FIT, reason=a.reason)
                        print(f"{_fmt_t(launcher.now())} {policy}: DOES NOT FIT {it.slug}: {a.reason}")
                    elif a.status == QUEUED:
                        still.append(it)
                        recs[it.slug].update(queued=True)
                    else:
                        launch(it, a)
                pending = still
                if pending and not running:       # nothing runs and nothing more can start: never placeable
                    for it in pending:
                        recs[it.slug].update(status=DOES_NOT_FIT, reason="queued with the whole pool free")
                    pending = []
            if not running:
                continue
            launcher.wait(running)
            for job in list(running):
                rc = launcher.poll(job)
                if rc is not None:
                    finish(job, rc)
    except BaseException:
        launcher.kill_all(running)
        raise

    return summarize(policy, ctx, recs, results, timeline, max_in_use, started_at, launcher.dry)


def summarize(policy, ctx, recs, results, timeline, max_in_use, started_at, dry) -> dict:
    groups = [recs[it.slug] for it in ctx.items]
    launched = [g for g in groups if g["launch_s"] is not None and g["end_s"] is not None]
    with_json = [g for g in groups if g["name"] in results and results[g["name"]].get("wall_s") is not None]
    ok = [g for g in groups if g["ok"] and g["name"] in results]
    steps, comm_total = [], 0.0
    for g in ok:
        data = results[g["name"]]
        s = data.get("step_ms") or [data.get("mean_ms", 0.0)] * int(data.get("steps", g["steps"]))
        steps.extend(float(x) for x in s)
        comm_total += float(data.get("comm_ms_mean") or 0.0) * len(s)
    n = len(steps)
    res = dict(
        policy=policy, dry_run=dry, started_at=started_at,
        makespan_s=max((g["end_s"] for g in launched), default=0.0),
        gpu_seconds=sum(g["d"] * float(results[g["name"]]["wall_s"]) for g in with_json),
        gpu_seconds_excl_setup=sum(g["d"] * max(0.0, float(results[g["name"]]["wall_s"])
                                                - float(results[g["name"]].get("setup_s") or 0.0))
                                   for g in with_json),
        gpu_seconds_held=sum(g["d"] * g["held_s"] for g in launched),
        gpu_seconds_decode=sum(g["d"] * sum(float(x) for x in (results[g["name"]].get("step_ms") or []))
                               for g in ok) / 1000.0,
        mean_step_ms=sum(steps) / n if n else None,
        p95_step_ms=RW._p95([(x, 1) for x in steps]),
        comm_ms_total=comm_total,
        comm_ms_mean=comm_total / n if n else None,
        decode_steps=n,
        groups_placed=sum(g["status"] == "placed" for g in groups),
        groups_queued=sum(g["queued"] for g in groups),
        groups_does_not_fit=sum(g["status"] == DOES_NOT_FIT for g in groups),
        does_not_fit=[g["name"] for g in groups if g["status"] == DOES_NOT_FIT],
        failures=[dict(name=g["name"], returncode=g["returncode"], error=g["error"]) for g in groups
                  if g["ok"] is False],
        max_gpus_in_use=max_in_use,
        groups=groups,
        timeline=timeline,
    )
    if dry:
        for k in ("gpu_seconds", "gpu_seconds_excl_setup", "gpu_seconds_decode", "comm_ms_total"):
            res[k] = None
        res["gpu_seconds_predicted_schedule"] = res.pop("gpu_seconds_held")
        res["gpu_seconds_held"] = None
    return res


# --------------------------------------------------------------------------- predictions

REL_KEYS = (("mean_step_ms", "mean_step_ms"), ("p95_step_ms", "p95_step_ms"),
            ("gpu_seconds", "gpu_seconds_decode"), ("makespan_s", "makespan_s"), ("comm_ms", "comm_ms_total"))


def predict(ctx: Ctx, policies, lam_key: str) -> dict:
    """replay_workload's simulation of the same workload / cost / fit / policies; no moves (live has none)."""
    workload = [(it.group, it.steps) for it in ctx.items]
    return RW.run(workload, ctx.pool, ctx.cost, ctx.measured, ctx.fits, [lam_key], ctx.tpot, 0.0, math.inf,
                  policies=policies)[lam_key]


def rel_err(measured: dict, predicted: dict) -> dict:
    out = {}
    for pk, mk in REL_KEYS:
        p, m = predicted.get(pk), measured.get(mk)
        if pk == "comm_ms" and not predicted.get("comm_ms_complete", True):
            p = None
        out[pk] = None if p in (None, 0) or m is None else (m - p) / p
    return out


# --------------------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cost", required=True, help="CostModel JSON (sibylkv.cost_model) or 'synthetic'")
    ap.add_argument("--fit", required=True, help="measured fit rows (results/scheduler/fit_<gpu>.jsonl)")
    ap.add_argument("--workload", required=True, help="prefix_len:siblings:overlap[:steps],...")
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--policies", default="ours,length_rule,always_split", help=f"comma-separated, of {POLICIES}")
    ap.add_argument("--lam", default="0", help="lambda (a number or inf)")
    ap.add_argument("--tpot", type=float, default=None, help="time-per-token target, ms per decode step")
    ap.add_argument("--accuracy-ok", default="bf16,fp8", help="precisions allowed on 1 GPU")
    ap.add_argument("--steps", type=int, default=512, help="decode steps for items without :steps")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--measured", default=None, help="comma-separated crossover CSVs (needed by policy oracle)")
    ap.add_argument("--worker-cmd", default=None, help="replace the launchers by this command (tests)")
    ap.add_argument("--dry-run", action="store_true", help="print the launch plan; launch and write nothing")
    ap.add_argument("--gpu-ids", default=None, help="GPU ids of the pool (default: CUDA_VISIBLE_DEVICES, else "
                    "0..pool-1)")
    ap.add_argument("--poll", type=float, default=0.2, help="seconds between polls")
    ap.add_argument("--pause-s", type=float, default=10.0, help="pause between policies")
    ap.add_argument("--timeout-s", type=float, default=0.0, help="kill a group after this many seconds (0: never)")
    ap.add_argument("--master-port-base", type=int, default=DEFAULT_PORT_BASE)
    ap.add_argument("--torchrun", default=None, help="torchrun executable (default: next to this python)")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--page", type=int, default=64)
    ap.add_argument("--budget-frac", type=float, default=0.03125)
    ap.add_argument("--reserve-gib", type=float, default=14.2, help="dummy weights per GPU (group_worker)")
    ap.add_argument("--seed", type=int, default=0, help="group i uses seed + i")
    return ap.parse_args(argv)


def _gpu_ids(spec, pool):
    if spec is None:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        ids = [x.strip() for x in cvd.split(",") if x.strip()] if cvd else [str(i) for i in range(pool)]
    else:
        ids = [x.strip() for x in spec.split(",") if x.strip()]
    if len(ids) < pool:
        raise SystemExit(f"--pool {pool} but only {len(ids)} GPU ids ({','.join(ids)})")
    return ids[:pool]


def _load_measured(spec, cost):
    if not spec:
        return None
    filt = dict((getattr(cost, "meta", None) or {}).get("filters") or {})
    method = filt.pop("method", None)
    gpu = filt.pop("gpu", None)
    filt = {k: (int(v) if k == "page" and v not in (None, "") else v) for k, v in filt.items()}
    return MeasuredCost(spec.split(","), method=method, gpu=gpu, filters=filt)


def _print_table(summary):
    print(f"\n{'policy':<13}{'span s':>8}{'GPU-s':>9}{'dec GPU-s':>10}{'pred':>9}{'mean ms':>9}{'pred':>8}"
          f"{'p95 ms':>8}{'nofit':>6}{'queued':>7}{'fail':>5}")
    f = lambda x, s: "-".rjust(int(s.split(".")[0])) if x is None else format(x, s)  # noqa: E731
    for pol, r in summary["policies"].items():
        p = r["predicted"]
        print(f"{pol:<13}{f(r['makespan_s'], '8.2f')}{f(r['gpu_seconds'], '9.2f')}"
              f"{f(r['gpu_seconds_decode'], '10.2f')}{f(p.get('gpu_seconds'), '9.2f')}"
              f"{f(r['mean_step_ms'], '9.2f')}{f(p.get('mean_step_ms'), '8.2f')}{f(r['p95_step_ms'], '8.2f')}"
              f"{r['groups_does_not_fit']:>6}{r['groups_queued']:>7}{len(r['failures']):>5}")


def main(argv=None):
    a = parse_args(argv)
    allowed = {p.strip() for p in a.accuracy_ok.split(",") if p.strip()}
    acc = {p: p in allowed for p in PRECISION_ORDER}
    items = parse_live_workload(a.workload, a.steps, acc)
    policies = [p.strip() for p in a.policies.split(",") if p.strip()]
    for p in policies:
        if p not in POLICIES:
            raise SystemExit(f"unknown policy {p!r}; expected one of {POLICIES}")
    lam_key = a.lam.strip()
    lam = math.inf if lam_key in ("inf", "infinity") else float(lam_key)
    cost = RW.load_cost(a.cost)
    measured = _load_measured(a.measured, cost)
    if "oracle" in policies and measured is None:
        raise SystemExit("policy oracle needs --measured")
    outdir = pathlib.Path(a.outdir)
    ctx = Ctx(items=items, pool=a.pool, gpu_ids=_gpu_ids(a.gpu_ids, a.pool), cost=cost,
              fits=fits_from_measured(a.fit), lam=lam, tpot=a.tpot, measured=measured, outdir=outdir,
              ports=Ports(a.master_port_base, check=not a.dry_run), seed=a.seed, layers=a.layers, page=a.page,
              budget_frac=a.budget_frac, reserve_gib=a.reserve_gib, python=sys.executable,
              worker=str(HERE / "group_worker.py"), torchrun=a.torchrun or default_torchrun(),
              worker_cmd=shlex.split(a.worker_cmd) if a.worker_cmd else None)
    launcher = DryLauncher() if a.dry_run else RealLauncher(a.poll, a.timeout_s)
    predicted = predict(ctx, policies, lam_key)

    per = {}
    for i, pol in enumerate(policies):
        if i:
            launcher.pause(a.pause_s)
        print(f"== policy {pol} (pool {a.pool}, GPUs {','.join(ctx.gpu_ids)}, lam {lam_key}"
              f"{'' if a.tpot is None else f', tpot {a.tpot} ms'}){' [dry run]' if a.dry_run else ''}")
        r = run_policy(pol, ctx, launcher)
        r["predicted"] = predicted[pol]
        r["rel_err"] = rel_err(r, predicted[pol])
        per[pol] = r

    summary = {
        "config": {"cost": a.cost, "fit": a.fit, "measured": a.measured, "pool": a.pool,
                   "gpu_ids": ctx.gpu_ids, "policies": policies, "lam": lam_key, "tpot_ms": a.tpot,
                   "accuracy_ok": sorted(allowed), "steps": a.steps, "layers": a.layers, "page": a.page,
                   "budget_frac": a.budget_frac, "reserve_gib": a.reserve_gib, "seed": a.seed,
                   "worker_cmd": a.worker_cmd, "dry_run": a.dry_run, "host": socket.gethostname(),
                   "predicted_by": "scripts/replay_workload.py (cost model, no moves)"},
        "workload": [{"name": it.slug, "prefix_len": it.group.prefix_len, "siblings": it.group.siblings,
                      "overlap": it.overlap, "union_factor": it.union_factor, "union_pages": it.group.union_pages,
                      "steps": it.steps} for it in items],
        "policies": per,
    }
    summary = json.loads(json.dumps(summary))
    _print_table(summary)
    if not a.dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"wrote {outdir / 'summary.json'}")
    return summary


if __name__ == "__main__":
    main()
