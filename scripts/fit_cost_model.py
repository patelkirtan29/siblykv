"""Fit the measured cost model (sibylkv.cost_model) on benchmark CSVs, validate it on held-out cells, print the
1-GPU vs split crossover table.

  python scripts/fit_cost_model.py --csv 'results/bench_kernels/a5000_*.csv' \
      'results/bench_sharded/a5000_256k_fused_graphs_pages.csv' --gpu a5000 --method sibyl_fi_union \
      --holdout 0.25 --seed 0 [--out results/scheduler/cost_<gpu>.json]

Accepts the crossover CSVs (results/crossover/*.csv) and the older bench_kernels / bench_sharded CSVs (mapping in
sibylkv.cost_model). Rows are filtered to one gpu, one method, page 64, CUDA-graph timings, page selection and the
allgather collective (each filter: --page/--graphs/--select/--collective, 'any' disables it).

Holdout: a --holdout fraction of the (prefix_len, siblings) cells is removed whole, a model is fitted on the rest
and scored on them (MAPE, MAPE per d, crossover agreement). The saved model is then refitted on ALL rows; its
in-sample scores are reported too. Crossover table, per prefix length, per (siblings, overlap, precision) cell:
measured and predicted whole-step ms (all layers) for each measured d, the winner, and its margin
(runner-up / winner - 1). Cells measured at one d only show that d plus the model's prediction for the other
fitted d (marked 'pred only'); a d the model has no rows for is shown as 'not fitted'.
"""
import argparse
import glob
import json
import os
import pathlib
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv import cost_model as CM  # noqa: E402
from sibylkv.cost_model import CostModel, ExtrapolationError  # noqa: E402
from sibylkv.scheduler_fit import read_csvs  # noqa: E402

PLAN_LENGTHS = (65536, 131072, 262144)
PLAN_SIBLINGS = (4, 8, 16, 32)
PLAN_WORLDS = (1, 2, 4)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", nargs="+", required=True, help="CSV paths or globs (quote globs)")
    ap.add_argument("--gpu", default=None, help="substring of the normalised gpu name (a5000, h100); "
                                                "required when the CSVs hold several gpus")
    ap.add_argument("--method", default=CM.PLAN_METHOD)
    ap.add_argument("--holdout", type=float, default=0.25, help="fraction of (prefix_len, siblings) cells held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9",
                    help="holdout seeds for the robustness summary (comma list; '' to skip)")
    ap.add_argument("--page", default="64")
    ap.add_argument("--graphs", default="yes")
    ap.add_argument("--select", default="pages")
    ap.add_argument("--collective", default="allgather")
    ap.add_argument("--out", default=None, help="default results/scheduler/cost_<gpu>.json")
    return ap.parse_args(argv)


def _any(v):
    return None if v in (None, "any") else v


def expand(patterns):
    paths = []
    for p in patterns:
        hits = sorted(glob.glob(p)) or ([p] if os.path.exists(p) else [])
        if not hits:
            print(f"warning: no file matches {p}")
        paths += [h for h in hits if h not in paths]
    return paths


def coverage(rows):
    """{(precision, d): {prefix_len: sorted siblings}}"""
    cov = {}
    for r in rows:
        cov.setdefault((r["kv_dtype"], r["world"]), {}).setdefault(r["prefix_len"], set()).add(r["siblings"])
    return {k: {L: sorted(v) for L, v in sorted(by.items())} for k, by in sorted(cov.items())}


def print_coverage(rows, all_rows, method):
    cov = coverage(rows)
    print(f"\n== data ({len(rows)} rows after filters)")
    for (p, d), by in cov.items():
        print(f"  {p:15s} d={d}: " + "; ".join(f"L={L} n={ns}" for L, ns in by.items()))
    for p in sorted({k[0] for k in cov}):
        missing = [d for d in PLAN_WORLDS if (p, d) not in cov]
        if missing:
            print(f"  {p}: NO rows for d={missing}")
    lengths = {r["prefix_len"] for r in rows}
    near = [L for L in PLAN_LENGTHS if not any(abs(x - L) / L < 0.02 for x in lengths)]
    if near:
        print(f"  plan lengths with no rows: {near}")
    others = sorted({(r["method"], r["world"]) for r in all_rows if r["method"] != method and r["world"] > 1})
    if others:
        print(f"  d>1 rows exist for other methods: {others}")


def fmt_metrics(name, v):
    if v["mape"] is None:
        return f"  {name}: no rows to score (skipped {v['skipped']})"
    per_d = "  ".join(f"d={d}: {e * 100:.1f}%" for d, e in v["per_d_mape"].items())
    agree = ("n/a (no cell measured at >= 2 d)" if v["crossover_agreement"] is None else
             f"{v['crossover_agreement'] * 100:.0f}% of {v['n_crossover_cells']} cells")
    extra = ""
    if v.get("crossover_regret"):
        dec = v["decisive_agreement"]
        extra = (f"\n             decisive agreement (measured margin >= {v['tie_margin'] * 100:.0f}%) "
                 f"{'n/a' if dec is None else f'{dec * 100:.0f}%'} of {v['n_decisive_cells']} cells; "
                 f"regret of the predicted winner: mean {v['crossover_regret']['mean'] * 100:.1f}% "
                 f"max {v['crossover_regret']['max'] * 100:.1f}%")
    return (f"  {name}: MAPE {v['mape'] * 100:.1f}% (max {v['max_ape'] * 100:.1f}%, {v['n_rows']} rows)  "
            f"per d: {per_d}  crossover agreement {agree}{extra}")


def seed_sweep(rows, a, seeds):
    """Held-out metrics for several holdout seeds (each: fit on the rest, score the held-out cells)."""
    out = []
    for seed in seeds:
        tr, te = CM.split_holdout(rows, a.holdout, seed)
        if not te:
            continue
        v = CostModel.fit(tr, gpu=a.gpu, method=a.method).validate(te)
        out.append(dict(seed=seed, held_out=sorted({(r["prefix_len"], r["siblings"]) for r in te}), mape=v["mape"],
                        crossover_agreement=v["crossover_agreement"], n_crossover_cells=v["n_crossover_cells"],
                        decisive_agreement=v["decisive_agreement"], regret=v["crossover_regret"]))
    return out


def print_sweep(sw):
    print(f"\n== holdout over {len(sw)} seeds (seed: MAPE, crossover agreement, regret mean/max)")
    for s in sw:
        ag = "n/a" if s["crossover_agreement"] is None else f"{s['crossover_agreement'] * 100:3.0f}%"
        rg = "-" if not s["regret"] else f"{s['regret']['mean'] * 100:.1f}%/{s['regret']['max'] * 100:.1f}%"
        print(f"  seed {s['seed']}: MAPE {s['mape'] * 100:5.1f}%  agree {ag} of {s['n_crossover_cells']}  "
              f"regret {rg}  held out {s['held_out']}")
    ags = [s["crossover_agreement"] for s in sw if s["crossover_agreement"] is not None]
    if ags:
        n_ok = sum(s["crossover_agreement"] * s["n_crossover_cells"] for s in sw if s["crossover_agreement"] is not None)
        n_all = sum(s["n_crossover_cells"] for s in sw if s["crossover_agreement"] is not None)
        print(f"  mean MAPE {sum(s['mape'] for s in sw) / len(sw) * 100:.1f}%; crossover agreement mean "
              f"{sum(ags) / len(ags) * 100:.0f}% (min {min(ags) * 100:.0f}%), pooled {n_ok:.0f}/{n_all} cells")


def crossover_table(model: CostModel, v, held=frozenset()):
    lines = []
    for L in sorted({c["prefix_len"] for c in v["cells"]}):
        lines.append(f"\n  prefix_len {L}   (ms per decode step, all {model.num_layers} layers; "
                     "* = held-out cell)")
        lines.append(f"  {'n':>3} {'overlap':34s} {'prec':14s} {'union':>6} | measured d:ms        "
                     f"| predicted d:ms       | win meas  win pred  margin(meas/pred)")
        for c in [c for c in v["cells"] if c["prefix_len"] == L]:
            meas, pred = c["measured_ms"], dict(c["predicted_ms"])
            notes = []
            for d in model.fitted_worlds(c["precision"]):
                if d not in pred:
                    pred[d] = model.predict_ms(L, c["siblings"], c["union_pages"], c["precision"], d)
                    notes.append(f"d={d} pred only")
            for d in PLAN_WORLDS:
                if d not in pred:
                    try:
                        model.predict_ms(L, c["siblings"], c["union_pages"], c["precision"], d)
                    except ExtrapolationError:
                        notes.append(f"d={d} not fitted")
            wp = min(pred, key=pred.get)

            def margin(t):
                s = sorted(t.values())
                return f"{(s[1] / s[0] - 1) * 100:+.0f}%" if len(s) > 1 else "-"
            star = "*" if (L, c["siblings"]) in held else " "
            lines.append(f" {star}{c['siblings']:>3} {c['overlap'].replace('recorded:', 'rec:')[:34]:34s} {c['precision'][:14]:14s} "
                         f"{c['union_pages']:6.0f} | "
                         f"{' '.join(f'{d}:{t:6.2f}' for d, t in meas.items()):20s} | "
                         f"{' '.join(f'{d}:{t:6.2f}' for d, t in sorted(pred.items())):20s} | "
                         f"d={c['winner_measured'] if len(meas) > 1 else '?':<6} d={wp:<6}  "
                         f"{margin(meas)}/{margin(pred)}  {'; '.join(notes)}")
    return lines


def main(argv=None):
    a = parse_args(argv)
    paths = expand(a.csv)
    if not paths:
        print("no CSVs")
        return 1
    all_rows = CM.normalize_rows(read_csvs(paths))
    rows = CM.filter_rows(all_rows, gpu=a.gpu, method=a.method, page=None if _any(a.page) is None else int(a.page),
                          graphs=_any(a.graphs), select=_any(a.select), collective=_any(a.collective))
    print(f"read {len(all_rows)} rows from {len(paths)} CSV(s): {', '.join(paths)}")
    if not rows:
        print(f"no rows for gpu={a.gpu} method={a.method} after filters "
              f"(methods present: {sorted({r['method'] for r in all_rows})})")
        return 1
    print_coverage(rows, [r for r in all_rows if CM.gpu_matches(r["gpu"], a.gpu)], a.method)

    train, test = CM.split_holdout(rows, a.holdout, a.seed)
    held = {(r["prefix_len"], r["siblings"]) for r in test}
    val = {}
    if test:
        mh = CostModel.fit(train, gpu=a.gpu, method=a.method)
        val["holdout"] = dict(mh.validate(test), held_out_cells=sorted(held), train_rows=len(train))
    model = CostModel.fit(rows, gpu=a.gpu, method=a.method)
    val["in_sample"] = model.validate(rows)

    print("\n== fitted terms (per layer; refit on all rows)")
    print("\n".join(model.describe()))
    print("\n== MAPE")
    if test:
        print(f"  held-out cells (L, n): {sorted(held)}")
        print(fmt_metrics("holdout  ", val["holdout"]))
    print(fmt_metrics("in-sample", val["in_sample"]))
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()] if a.seeds else []
    if seeds and a.holdout > 0:
        val["seed_sweep"] = seed_sweep(rows, a, seeds)
        print_sweep(val["seed_sweep"])
    print("\n== crossover (which d wins; margin = runner-up / winner - 1)")
    print("\n".join(crossover_table(model, val["in_sample"], held)))

    out = pathlib.Path(a.out or f"results/scheduler/cost_{model.gpu}.json")
    model.meta = dict(csvs=paths, filters=dict(gpu=a.gpu, method=a.method, page=a.page, graphs=a.graphs,
                                                select=a.select, collective=a.collective),
                      holdout=dict(fraction=a.holdout, seed=a.seed), coverage={
                          f"{p}|d={d}": {str(L): ns for L, ns in by.items()} for (p, d), by in coverage(rows).items()})
    d = model.to_json()
    d["validation"] = CM.jsonable(val)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
