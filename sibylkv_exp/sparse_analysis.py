"""Aggregate eval_sparse_decode.py results: one row per (task, model, prefix length, setting), pooled over seeds.

needle rows: questions, correct, accuracy with a Wilson 95% interval (pooled over seeds), share of the
prefix attended per sibling. fidelity rows: mean KL, top-1 agreement and NLL change over seeds.
"""
from __future__ import annotations

import math
import pathlib
from collections import defaultdict

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95):
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def summarize(runs):
    """runs: loaded result JSONs -> list of row dicts."""
    groups = defaultdict(list)
    for run in runs:
        a = run["args"]
        for name, s in run["settings"].items():
            key = (a["task"], pathlib.Path(a["model"]).name, a["prefix_tokens"], name)
            groups[key].append((run, s))
    rows = []
    mean = lambda xs: sum(xs) / len(xs)
    for (task, model, prefix_tokens, name), items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        s0 = items[0][1]
        row = dict(task=task, model=model, prefix_tokens=prefix_tokens, setting=name, mode=s0["mode"],
                   topk_ratio=s0["topk_ratio"], block_size=s0["block_size"], seeds=len(items),
                   prefix_frac_attended=mean([s["prefix_tokens_attended"] / run["prefix_len"] for run, s in items]))
        if "union_factor_blk" in s0:
            row["union_factor_blk"] = mean([s["union_factor_blk"] for _, s in items])
        if task == "needle":
            correct = [int(c) for _, s in items for c in s["correct"]]
            row.update(questions=len(correct), correct=sum(correct), accuracy=sum(correct) / len(correct))
            row["ci_low"], row["ci_high"] = wilson(row["correct"], row["questions"])
        else:
            for key in ("kl_mean", "top1_agreement", "delta_nll_mean"):
                row[key] = mean([s[key] for _, s in items])
        rows.append(row)
    return rows
