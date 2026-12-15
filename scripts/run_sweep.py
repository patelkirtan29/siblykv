"""Run (or resume) an overlap sweep. Re-running the same command skips finished runs and retries failed ones.

  python scripts/run_sweep.py configs/sweeps/overlap_main.json --dry-run     # print plan + commands, run nothing
  python scripts/run_sweep.py configs/sweeps/overlap_main.json               # run everything still pending
  python scripts/run_sweep.py configs/sweeps/overlap_main.json --only many_questions --limit 4
  python scripts/run_sweep.py configs/sweeps/overlap_main.json --shard 2/4            # one SLURM array task

Each run is a separate `scripts/measure_overlap.py` process (a crash/OOM costs one run, not the sweep),
or, with --in-process, a call in this process that reuses the loaded model (use on Zaratan, where
imports + model load from /scratch cost minutes per process).
Results: results/sweeps/<name>/{sweep.json,data/,runs/<run_id>/{status.json,log.txt}}
"""
import argparse
import os
import signal
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sibylkv_exp.config import ConfigError, SweepSpec  # noqa: E402
from sibylkv_exp.runner import InProcessExecutor, parse_shard, run_sweep, subprocess_executor  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="sweep JSON (see configs/sweeps/)")
    ap.add_argument("--root", default="results/sweeps")
    ap.add_argument("--dry-run", action="store_true", help="show what would run; touch nothing")
    ap.add_argument("--max-attempts", type=int, default=3, help="stop retrying a run after this many failures")
    ap.add_argument("--force", action="store_true", help="re-run everything, including finished runs")
    ap.add_argument("--only", help="substring of run_id to select (e.g. many_questions, _s0_, _n8_)")
    ap.add_argument("--shard", help="i/k: run only this disjoint 1/k of the sweep (e.g. $SLURM_ARRAY_TASK_ID/4)")
    ap.add_argument("--limit", type=int, help="run at most this many runs this invocation")
    ap.add_argument("--timeout", type=float, help="per-run timeout in seconds (subprocess mode only)")
    ap.add_argument("--in-process", action="store_true",
                    help="load the model once and run every config in this process (much less per-run "
                         "overhead on slow shared file systems; a hard crash ends the invocation)")
    a = ap.parse_args(argv)
    try:
        spec = SweepSpec.load(a.spec)
        n = len(spec.expand())
        shard = parse_shard(a.shard) if a.shard else None
    except (ConfigError, OSError, ValueError) as e:
        sys.exit(f"invalid arguments: {e}")
    print(f"sweep {spec.name!r}: {n} runs" + (f", shard {a.shard}" if shard else ""))

    def on_sigterm(signum, frame):  # SLURM time limit / scancel: record the current run as interrupted
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)
    executor = InProcessExecutor() if a.in_process and not a.dry_run else subprocess_executor
    c = run_sweep(spec, a.root, executor=executor, max_attempts=a.max_attempts, force=a.force, only=a.only,
                  shard=shard, limit=a.limit, timeout=a.timeout, dry_run=a.dry_run)
    print("summary:", ", ".join(f"{k}={v}" for k, v in c.items()))
    return 1 if c["failed"] or c["exhausted"] else 0


if __name__ == "__main__":
    sys.exit(main())
