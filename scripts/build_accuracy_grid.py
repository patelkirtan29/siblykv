"""Build the scheduler's accuracy grid from eval_sparse_decode result JSONs.

  python scripts/build_accuracy_grid.py --inputs results/sparse_decode \\
      --selector indexer --indexer-ckpt _long.pt --skip-layers 0 1 27 \\
      --out results/scheduler/accuracy_grid_a5000.json

Output (docs/superpowers/plans/2026-12-01-quant-scheduler.md, "Step 1"):
  {"<prefix_len>": {"<precision>": {"needle", "needle_drop", "top1", "kl", "seeds", ...}}, "_sources": ..., ...}
Keys starting with "_" are metadata (scheduler_eval.read_grid skips them).

  prefix_len   the run's --prefix-tokens bucketed to the nearest power of two (260000 -> 262144); only --lengths kept.
  precision    args.kv_precision (absent in older JSONs = bf16).
  needle       mean over seeds of the --mode/--k/--page setting's needle accuracy (several runs of one seed are
               averaged first). seeds = distinct needle seeds.
  needle_drop  100 * (bf16 needle - needle), points, against bf16 at the same length, on the seeds both have
               (drop_seeds); all seeds if they share none. null if there is no bf16 needle at that length.
  top1, kl     mean top1_agreement / kl_mean of the same setting over fidelity runs (fidelity_seeds); null if none.

Filters: --selector, --indexer-ckpt (substring), --model (substring) apply to every run. --skip-layers,
--kv-store (absent = fake) and --kv-prefill (absent = bf16) describe how the quantized KV is stored, so they apply
only to quantized runs; bf16 runs are the baseline and always match. Runs with kv_keep_keys are skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib
import statistics

PRECISIONS = ("bf16", "fp8", "int4_kc")
LENGTHS = (65536, 131072, 262144)


def nominal_prefix(n: int) -> int:
    return 2 ** round(math.log2(int(n)))


def _files(inputs):
    out = []
    for item in inputs:
        p = pathlib.Path(item)
        if p.is_dir():
            out += sorted(p.rglob("*.json"))
        elif p.is_file():
            out.append(p)
        else:
            out += [pathlib.Path(x) for x in sorted(glob.glob(item, recursive=True))]
            out += [x for d in sorted(glob.glob(item)) if pathlib.Path(d).is_dir()
                    for x in sorted(pathlib.Path(d).rglob("*.json"))]
    seen, uniq = set(), []
    for f in out:
        if f.suffix == ".json" and f.is_file() and f.resolve() not in seen:
            seen.add(f.resolve())
            uniq.append(f)
    return uniq


def load_runs(inputs) -> list[dict]:
    """Normalized runs from eval_sparse_decode JSONs (other JSONs are ignored)."""
    runs = []
    for f in _files(inputs):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("args"), dict) or not isinstance(d.get("settings"), dict):
            continue
        a = d["args"]
        if a.get("task") not in ("needle", "fidelity") or a.get("prefix_tokens") is None:
            continue
        runs.append(dict(
            source=str(f), task=a["task"], seed=a.get("seed", 0), prefix_tokens=int(a["prefix_tokens"]),
            prefix_len=d.get("prefix_len"), precision=a.get("kv_precision") or "bf16",
            skip_layers=a.get("kv_skip_layers"), selector=a.get("selector") or "oracle",
            indexer_ckpt=a.get("indexer_ckpt") or "", model=a.get("model") or "",
            kv_store=a.get("kv_store") or "fake", kv_prefill=a.get("kv_prefill") or "bf16",
            keep_keys=bool(a.get("kv_keep_keys")), settings=d["settings"]))
    return runs


def matches(run, selector=None, indexer_ckpt=None, model=None, skip_layers=None, kv_store=None, kv_prefill=None):
    if run["keep_keys"]:
        return False
    if selector is not None and run["selector"] != selector:
        return False
    if indexer_ckpt is not None and indexer_ckpt not in run["indexer_ckpt"]:
        return False
    if model is not None and model not in run["model"]:
        return False
    if run["precision"] == "bf16":
        return True
    if skip_layers is not None and sorted(run["skip_layers"] or []) != sorted(skip_layers):
        return False
    if run["skip_layers"] is None and skip_layers:
        return False
    if kv_store is not None and run["kv_store"] != kv_store:
        return False
    if kv_prefill is not None and run["kv_prefill"] != kv_prefill:
        return False
    return True


def setting(run, mode, k, page):
    for s in run["settings"].values():
        if (isinstance(s, dict) and s.get("mode") == mode and s.get("block_size") == page
                and s.get("topk_ratio") is not None and math.isclose(s["topk_ratio"], k, rel_tol=1e-6)):
            return s
    return None


def _by_seed(pairs):
    """[(seed, value)] -> {seed: mean value}."""
    acc = {}
    for seed, v in pairs:
        acc.setdefault(seed, []).append(v)
    return {s: statistics.fmean(v) for s, v in sorted(acc.items())}


def build_grid(runs, mode="topk_blk", k=0.03125, page=64, lengths=LENGTHS, precisions=PRECISIONS):
    cells = {}                                     # (P, p) -> {"needle": [(seed, v)], "top1": ..., "kl": ..., src}
    for r in runs:
        P = nominal_prefix(r["prefix_tokens"])
        if P not in lengths:
            continue
        s = setting(r, mode, k, page)
        if s is None:
            continue
        c = cells.setdefault((P, r["precision"]), dict(needle=[], top1=[], kl=[], sources=[]))
        if r["task"] == "needle" and s.get("accuracy") is not None:
            c["needle"].append((r["seed"], float(s["accuracy"])))
        elif r["task"] == "fidelity" and s.get("top1_agreement") is not None:
            c["top1"].append((r["seed"], float(s["top1_agreement"])))
            if s.get("kl_mean") is not None:
                c["kl"].append((r["seed"], float(s["kl_mean"])))
        else:
            continue
        c["sources"].append(r["source"])

    grid, sources = {}, {}
    for (P, p), c in sorted(cells.items()):
        needle = _by_seed(c["needle"])
        top1, kl = _by_seed(c["top1"]), _by_seed(c["kl"])
        grid.setdefault(P, {})[p] = dict(
            needle=statistics.fmean(needle.values()) if needle else None, needle_drop=None,
            top1=statistics.fmean(top1.values()) if top1 else None,
            kl=statistics.fmean(kl.values()) if kl else None,
            seeds=len(needle), fidelity_seeds=len(top1), needle_by_seed=needle, drop_seeds=None)
        sources.setdefault(str(P), {})[p] = sorted(set(c["sources"]))
    for P, row in grid.items():
        base = row.get("bf16", {}).get("needle_by_seed") or {}
        for p, cell in row.items():
            mine = cell["needle_by_seed"]
            if not base or not mine:
                continue
            shared = sorted(set(base) & set(mine))
            if shared:
                b = statistics.fmean(base[s] for s in shared)
                m = statistics.fmean(mine[s] for s in shared)
            else:
                shared = sorted(mine)
                b, m = statistics.fmean(base.values()), cell["needle"]
            cell["needle_drop"] = 0.0 if p == "bf16" else round(100.0 * (b - m), 4)
            cell["drop_seeds"] = shared
    out = {str(P): {p: dict(v, needle_by_seed={str(s): x for s, x in v["needle_by_seed"].items()})
                    for p, v in row.items()} for P, row in sorted(grid.items())}
    missing = []
    for P in lengths:
        for p in precisions:
            cell = grid.get(P, {}).get(p)
            gaps = [what for what, ok in (("needle", cell and cell["needle"] is not None),
                                          ("needle_drop", cell and cell["needle_drop"] is not None),
                                          ("fidelity", cell and cell["top1"] is not None)) if not ok]
            if gaps:
                missing.append([str(P), p, gaps])
    return out, sources, missing


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def report(grid, missing):
    print(f"{'prefix':>7} {'prec':>8} {'needle':>7} {'drop pts':>8} {'top1':>6} {'kl':>7} {'seeds':>5} "
          f"{'fid':>3}  drop seeds")
    for P, row in grid.items():
        if P.startswith("_"):
            continue
        for p, c in row.items():
            print(f"{P:>7} {p:>8} {_fmt(c['needle'], '7.4f')} {_fmt(c['needle_drop'], '8.2f')} "
                  f"{_fmt(c['top1'], '6.3f')} {_fmt(c['kl'], '7.4f')} {c['seeds']:>5} {c['fidelity_seeds']:>3}  "
                  f"{c['drop_seeds'] if c['drop_seeds'] is not None else '-'}")
    if missing:
        print("\nmissing cells (prefix, precision: what):")
        for P, p, gaps in missing:
            print(f"  {P:>7} {p:>8}: {', '.join(gaps)}")
    else:
        print("\nno missing cells")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="+", default=["results/sparse_decode"],
                    help="result dirs (searched recursively), JSON files or globs")
    ap.add_argument("--mode", default="topk_blk", help="scored selection mode")
    ap.add_argument("--k", type=float, default=0.03125, help="topk ratio of the scored setting")
    ap.add_argument("--page", type=int, default=64, help="block/page size of the scored setting")
    ap.add_argument("--selector", default=None, help="oracle | indexer (absent in older JSONs = oracle)")
    ap.add_argument("--indexer-ckpt", default=None, help="keep runs whose indexer_ckpt contains this")
    ap.add_argument("--model", default=None, help="keep runs whose model contains this")
    ap.add_argument("--skip-layers", type=int, nargs="*", default=None,
                    help="quantized runs' kv_skip_layers must equal this set (bf16 runs always match)")
    ap.add_argument("--kv-store", default=None, help="fake | real (absent = fake); quantized runs only")
    ap.add_argument("--kv-prefill", default=None, help="bf16 | quant (absent = bf16); quantized runs only")
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS), help="nominal prefix lengths kept")
    ap.add_argument("--precisions", nargs="+", default=list(PRECISIONS), help="precisions expected (missing list)")
    ap.add_argument("--out", default="results/scheduler/accuracy_grid_a5000.json")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    runs = [r for r in load_runs(a.inputs)
            if matches(r, a.selector, a.indexer_ckpt, a.model, a.skip_layers, a.kv_store, a.kv_prefill)]
    grid, sources, missing = build_grid(runs, a.mode, a.k, a.page, tuple(a.lengths), tuple(a.precisions))
    report(grid, missing)
    grid["_meta"] = dict(mode=a.mode, k=a.k, page=a.page, selector=a.selector, indexer_ckpt=a.indexer_ckpt,
                         model=a.model, skip_layers=a.skip_layers, kv_store=a.kv_store, kv_prefill=a.kv_prefill,
                         inputs=a.inputs, needle_drop="100 * (bf16 - precision) needle accuracy, points, on "
                                                      "drop_seeds (seeds shared with bf16)")
    grid["_sources"] = sources
    grid["_missing"] = missing
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(grid, indent=1))
    print(f"\nwrote {out}")
    return grid


if __name__ == "__main__":
    main()
