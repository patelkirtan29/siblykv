"""Summarise a decode-step replay benchmark (scripts/bench_decode.py --replay). CPU-only.

  python scripts/analyze_bench.py bench_selections

Reads results/sweeps/<name>/bench/replay.csv and writes bench_summary.csv and bench_<doc>.png next to
it; likewise shards.csv -> shards_summary.csv + shards.png and indexer.csv -> indexer_summary.csv +
indexer.png when bench_decode.py wrote them (--shards, --indexer). Exits 1 if a check fails: union gather
must give the same outputs as per-request sparse, the sharded result must equal the unsharded one, and the
union factor recomputed from saved selections must match the one recorded during decoding.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sibylkv_exp.bench_analysis import analyze  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="sweep name (directory under --root)")
    ap.add_argument("--root", default="results/sweeps")
    a = ap.parse_args(argv)
    try:
        res = analyze(a.root, a.name)
    except FileNotFoundError as e:
        sys.exit(f"{e}; run scripts/bench_decode.py --replay {a.root}/{a.name} first")
    print(f"-> {res['dir']}: {', '.join(res['files'])}")
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
