"""Resumable sweep execution.

Layout under <root>/<sweep name>/:
  sweep.json                   frozen spec + expanded run list
  data/overlap_<run_id>.csv    measure_overlap.py outputs (written atomically by that script)
  runs/<run_id>/status.json    state machine: running -> done | failed | interrupted
  runs/<run_id>/log.txt        stdout+stderr of every attempt

Re-running the same command is the resume path: runs whose status is `done` AND whose output
verifies are skipped; everything else (never run, failed, interrupted, crashed while `running`,
output missing/corrupt) runs again, up to --max-attempts failures per run.
"""
from __future__ import annotations

import contextlib
import csv
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import traceback

from .config import ExperimentConfig, SweepSpec

REPO = pathlib.Path(__file__).resolve().parents[1]
MEASURE_SCRIPT = REPO / "scripts" / "measure_overlap.py"
CSV_FIELDS = ("step", "layer", "n_distinct", "jaccard_tok", "jaccard_blk", "union_factor_blk",
              "implied_overlap_blk", "blocks_per_sibling", "prefix_mass_in_topk")


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


class SweepPaths:
    def __init__(self, root, name):
        self.dir = pathlib.Path(root) / name
        self.data = self.dir / "data"
        self.spec = self.dir / "sweep.json"

    def run_dir(self, run_id):
        return self.dir / "runs" / run_id

    def status(self, run_id):
        return self.run_dir(run_id) / "status.json"

    def log(self, run_id):
        return self.run_dir(run_id) / "log.txt"

    def csv(self, run_id):
        return self.data / f"overlap_{run_id}.csv"

    def samples(self, run_id):
        return self.data / f"overlap_{run_id}_samples.json"


def read_status(paths, run_id):
    try:
        return json.loads(paths.status(run_id).read_text())
    except (OSError, ValueError):
        return None


def verify_output(cfg: ExperimentConfig, csv_path):
    """(ok, reason). A complete output has every column, steps 0..steps-1, and the same layer count per step."""
    try:
        with open(csv_path, newline="") as f:
            rd = csv.DictReader(f)
            missing = set(CSV_FIELDS) - set(rd.fieldnames or [])
            if missing:
                return False, f"missing columns {sorted(missing)}"
            per_step = {}
            for r in rd:
                per_step[int(r["step"])] = per_step.get(int(r["step"]), 0) + 1
    except (OSError, ValueError, KeyError) as e:
        return False, f"unreadable output: {e}"
    if sorted(per_step) != list(range(cfg.steps)):
        return False, f"expected steps 0..{cfg.steps - 1}, found {len(per_step)} steps"
    if len(set(per_step.values())) != 1:
        return False, "inconsistent layer counts across steps"
    return True, ""


def read_perf(paths, run_id):
    """The `perf` block measure_overlap.py writes into the samples JSON (memory, timings), or {}."""
    try:
        return json.loads(paths.samples(run_id).read_text()).get("perf") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def doc_fingerprint(path):
    """sha256 over the document file(s) (names + bytes), for provenance. None if unset/missing."""
    if path is None:
        return None
    p = pathlib.Path(path)
    if not p.exists():
        return None
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def subprocess_executor(cmd, log_path, timeout=None):
    """Run cmd, appending output to log_path; returns the exit code (-9 on timeout)."""
    with open(log_path, "a") as log:
        log.write(f"\n=== {now()}  {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            log.write(f"\n=== timed out after {timeout}s\n")
            return -9
        except BaseException:  # Ctrl-C etc.: don't leave an orphan holding the GPU
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise


class InProcessExecutor:
    """Run configs inside this process via measure_overlap.main, keeping the model loaded across runs.

    On shared file systems importing torch/transformers and loading weights can cost minutes per
    process; this pays it once per sweep invocation instead of once per config. Trade-offs: no
    per-run --timeout, and a crash that kills the interpreter ends the invocation (the run is left
    `running` and re-runs on resume). A CUDA error poisons the context, so it sets `abort` and the
    runner stops instead of failing every remaining run.
    """

    def __init__(self, main=None):
        self._main = main
        self.models = {}
        self.abort = False

    def _load_main(self):
        if self._main is None:
            spec = importlib.util.spec_from_file_location("measure_overlap", MEASURE_SCRIPT)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._main = mod.main
        return self._main

    def __call__(self, cmd, log_path, timeout=None):
        argv = cmd[2:]  # drop [python, script]
        with open(log_path, "a") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            print(f"\n=== {now()}  (in-process) {' '.join(cmd)}", flush=True)
            if timeout is not None:
                print("=== note: --timeout is not enforced in-process", flush=True)
            try:
                self._load_main()(argv, models=self.models)
                return 0
            except Exception as e:  # noqa: BLE001 - any run failure is recorded, the sweep goes on
                traceback.print_exc(file=log)
                msg = str(e)
                if "out of memory" in msg.lower():
                    _free_cuda()
                elif "CUDA error" in msg or "device-side assert" in msg:
                    self.abort = True
                return 1
            finally:
                _free_cuda()


def _free_cuda():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def log_tail(path, n=15):
    try:
        return "".join(pathlib.Path(path).read_text(errors="ignore").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


def parse_shard(text):
    """'i/k' -> (i, k) with 0 <= i < k. Shard i owns runs whose index in spec.expand() is i mod k."""
    try:
        i, k = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"shard must look like i/k, got {text!r}")
    if not 0 <= i < k:
        raise ValueError(f"shard index must satisfy 0 <= i < k, got {text!r}")
    return i, k


def plan(spec: SweepSpec, root, *, max_attempts=3, force=False, only=None, shard=None):
    """[(cfg, action, reason)] with action in {skip_done, run, skip_exhausted}. Pure read-only.
    shard=(i, k) keeps a disjoint 1/k of the runs, so k concurrent runners (e.g. a SLURM array) never collide."""
    paths = SweepPaths(root, spec.name)
    out = []
    for idx, cfg in enumerate(spec.expand()):
        if shard and idx % shard[1] != shard[0]:
            continue
        if only and only not in cfg.run_id:
            continue
        st = read_status(paths, cfg.run_id)
        ok, why = verify_output(cfg, paths.csv(cfg.run_id))
        if force:
            out.append((cfg, "run", "forced"))
        elif ok:  # a verified, atomically written output is authoritative whatever the status says
            out.append((cfg, "skip_done", "done" if st and st.get("state") == "done" else "adopted verified output"))
        elif st is not None and st.get("state") == "failed" and st.get("attempts", 0) >= max_attempts:
            out.append((cfg, "skip_exhausted", f"failed {st['attempts']}x; raise --max-attempts to retry"))
        else:
            state = st.get("state") if st else "new"
            out.append((cfg, "run", f"output invalid: {why}" if state == "done" else state))
    return out


def run_sweep(spec: SweepSpec, root, *, executor=subprocess_executor, python=None, max_attempts=3,
              force=False, only=None, shard=None, limit=None, timeout=None, dry_run=False, log=print) -> dict:
    """Execute the pending part of a sweep. Returns counts: done/skipped/failed/exhausted/pending."""
    paths = SweepPaths(root, spec.name)
    python = python or sys.executable
    items = plan(spec, root, max_attempts=max_attempts, force=force, only=only, shard=shard)
    counts = dict(done=0, skipped=0, failed=0, exhausted=0, pending=0)
    if not dry_run:
        old = None
        try:
            old = json.loads(paths.spec.read_text())
        except (OSError, ValueError):
            pass
        new = dict(spec=spec.to_dict(), runs=[dict(run_id=c.run_id, config=c.to_dict()) for c in spec.expand()])
        if old is not None and old != new:
            log(f"note: {paths.spec} differs from the previous spec; run_ids are content-hashed so "
                f"existing results stay valid")
        atomic_write_json(paths.spec, new)
    ran = 0
    for i, (cfg, action, reason) in enumerate(items, 1):
        tag = f"[{i}/{len(items)}] {cfg.run_id}"
        if action == "skip_done":
            counts["skipped"] += 1
            st = read_status(paths, cfg.run_id)
            if not dry_run and (st is None or st.get("state") != "done"):  # adopt verified output
                atomic_write_json(paths.status(cfg.run_id), dict(
                    run_id=cfg.run_id, config=cfg.to_dict(), state="done", attempts=(st or {}).get("attempts", 0),
                    adopted=True, finished_at=now(), outputs=dict(csv=str(paths.csv(cfg.run_id)),
                    samples=str(paths.samples(cfg.run_id)))))
            log(f"{tag}: skip ({reason})")
            continue
        if action == "skip_exhausted":
            counts["exhausted"] += 1
            log(f"{tag}: skip ({reason})")
            continue
        if limit is not None and ran >= limit:
            counts["pending"] += 1
            continue
        cmd = [python, str(MEASURE_SCRIPT)] + cfg.cli_args(paths.data)
        if dry_run:
            counts["pending"] += 1
            log(f"{tag}: would run ({reason})\n    {' '.join(cmd)}")
            continue
        ran += 1
        prev = read_status(paths, cfg.run_id) or {}
        attempts = prev.get("attempts", 0) if not force else 0
        base = dict(run_id=cfg.run_id, config=cfg.to_dict(), cmd=cmd, attempts=attempts,
                    doc_fingerprint=doc_fingerprint(cfg.doc), outputs=dict(csv=str(paths.csv(cfg.run_id)),
                    samples=str(paths.samples(cfg.run_id))), started_at=now())
        atomic_write_json(paths.status(cfg.run_id), {**base, "state": "running"})
        paths.data.mkdir(parents=True, exist_ok=True)
        paths.log(cfg.run_id).parent.mkdir(parents=True, exist_ok=True)
        log(f"{tag}: running ({reason})")
        try:
            rc = executor(cmd, paths.log(cfg.run_id), timeout)
        except BaseException:
            atomic_write_json(paths.status(cfg.run_id), {**base, "state": "interrupted", "finished_at": now()})
            log(f"{tag}: interrupted; re-run the same command to resume")
            raise
        ok, why = verify_output(cfg, paths.csv(cfg.run_id)) if rc == 0 else (False, f"exit code {rc}")
        if ok:
            counts["done"] += 1
            perf = read_perf(paths, cfg.run_id)
            atomic_write_json(paths.status(cfg.run_id), {**base, "state": "done", "returncode": 0,
                                                         "finished_at": now(), "perf": perf})
            log(f"{tag}: done" + (f"  peak {perf['peak_reserved_gib']} GiB reserved, {perf['run_s']} s"
                                  if "peak_reserved_gib" in perf and "run_s" in perf else ""))
        else:
            counts["failed"] += 1
            atomic_write_json(paths.status(cfg.run_id), {
                **base, "state": "failed", "attempts": attempts + 1, "returncode": rc, "error": why,
                "log_tail": log_tail(paths.log(cfg.run_id)), "finished_at": now()})
            log(f"{tag}: FAILED ({why}); see {paths.log(cfg.run_id)}")
            if getattr(executor, "abort", False):
                log("aborting: unrecoverable CUDA error; resubmit to resume in a fresh process")
                break
    return counts

