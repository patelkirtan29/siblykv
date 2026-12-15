"""Aggregate a finished (or partially finished) sweep into tables and plots. CPU-only.

  python scripts/analyze_overlap.py overlap_main
  python scripts/analyze_overlap.py overlap_main --fix siblings=8 --fix block_size=64
  python scripts/analyze_overlap.py overlap_docs --fix doc=pride_and_prejudice   # per-axis plots for one document

Writes results/sweeps/<name>/analysis/{runs.csv, summary.csv, overlap_curves.png,
overlap_vs_params.png, union_factor.png, checks.txt}, plus overlap_by_doc.png when the sweep has several documents. Prints sanity-check results and peak GPU
memory / timings recorded by each run; exits 1 if any check is an error. Seeds are averaged (mean +/- std across seeds).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sibylkv_exp.analysis import analyze  # noqa: E402


def parse_fix(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = v if k == "doc" else float(v) if k == "topk_ratio" else int(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="sweep name (directory under --root)")
    ap.add_argument("--root", default="results/sweeps")
    ap.add_argument("--outdir")
    ap.add_argument("--fix", action="append", metavar="AXIS=VALUE",
                    help="hold an axis at this value in the plots (default: sweep's `reference`, else median)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = analyze(a.root, a.name, a.outdir, parse_fix(a.fix), plots=not a.no_plots)
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"{res['records']} runs analysed -> {res.get('outdir', '-')}: {', '.join(res['files'])}")
    return 1 if res.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
