"""Summaries and plots for eval_sparse_decode.py outputs.

  python scripts/analyze_sparse_eval.py results/sparse_decode/<dir> [more dirs]

Writes <first dir>/analysis/summary.csv and, per (model, prefix length):
  needle_<model>_p<P>.png    accuracy (Wilson 95% CI) vs share of the prefix each sibling attends
  fidelity_<model>_p<P>.png  KL(dense || sparse) vs share of the prefix attended
Comparing modes at the same x (tokens read) is the fair, matched-budget comparison.
"""
import csv
import json
import os
import pathlib
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv_exp.sparse_analysis import summarize  # noqa: E402

STYLE = {"dense": ("black", "*"), "topk_tok": ("tab:red", "o"), "topk_blk": ("tab:blue", "s"),
         "union_blk": ("tab:green", "^")}


def main(dirs):
    runs = [json.loads(p.read_text()) for d in dirs for p in sorted(pathlib.Path(d).glob("*.json"))]
    if not runs:
        sys.exit(f"no result JSONs in {dirs}")
    rows = summarize(runs)
    out = pathlib.Path(dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "model", "prefix_tokens", "setting"), k))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(runs)} runs -> {len(rows)} rows: {out / 'summary.csv'}")
    for r in rows:
        if r["task"] == "needle":
            print(f"{r['model']:24s} P={r['prefix_tokens']:<7} {r['setting']:24s} acc {r['accuracy']:.3f} "
                  f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['questions']:<4} read {100 * r['prefix_frac_attended']:5.1f}%")
        else:
            print(f"{r['model']:24s} P={r['prefix_tokens']:<7} {r['setting']:24s} KL {r['kl_mean']:.4f} "
                  f"top-1 {r['top1_agreement']:.3f} read {100 * r['prefix_frac_attended']:5.1f}%")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for task, ykey in (("needle", "accuracy"), ("fidelity", "kl_mean")):
        for model, P in sorted({(r["model"], r["prefix_tokens"]) for r in rows if r["task"] == task}):
            sel = [r for r in rows if r["task"] == task and r["model"] == model and r["prefix_tokens"] == P]
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for mode, (color, marker) in STYLE.items():
                pts = sorted((r for r in sel if r["mode"] == mode), key=lambda r: r["prefix_frac_attended"])
                if not pts:
                    continue
                x = [100 * r["prefix_frac_attended"] for r in pts]
                y = [r[ykey] for r in pts]
                if task == "needle":
                    err = [[r["accuracy"] - r["ci_low"] for r in pts], [r["ci_high"] - r["accuracy"] for r in pts]]
                    ax.errorbar(x, y, yerr=err, fmt=marker, color=color, capsize=3, label=mode)
                else:
                    ax.plot(x, y, marker, color=color, label=mode)
                for r, xi, yi in zip(pts, x, y):
                    if r["block_size"] or r["topk_ratio"]:
                        ax.annotate(f"k{r['topk_ratio']:g}" + (f" b{r['block_size']}" if r["block_size"] else ""),
                                    (xi, yi), fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax.set_xscale("log")
            ax.set_xlabel("share of prefix attended per sibling (%)")
            ax.set_ylabel("needle accuracy" if task == "needle" else "KL(dense || sparse)")
            ax.set_title(f"{model}, {P // 1024}K prefix")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / f"{task}_{model}_p{P}.png", dpi=150)
            plt.close(fig)
    print(f"plots in {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
