"""Sanity checks on one finished run, beyond "the CSV is complete" (runner.verify_output).

check_run returns [(level, message)], level "error" (the numbers cannot be right) or "warn"
(suspicious; look at the samples). Bounds follow from the metric definitions in sibylkv/overlap.py.
"""
from __future__ import annotations

import math

EPS = 1e-3


def check_run(cfg, rows, samples=None) -> list:
    out = []
    n, k, B = cfg.siblings, cfg.topk, cfg.block_size

    def err(msg):
        out.append(("error", msg))

    bad_rows = 0
    for r in rows:
        vals = [r[m] for m in ("jaccard_tok", "jaccard_blk", "union_factor_blk", "implied_overlap_blk",
                               "blocks_per_sibling", "prefix_mass_in_topk")]
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            bad_rows += 1
            continue
        ok = (-EPS <= r["jaccard_tok"] <= 1 + EPS and -EPS <= r["jaccard_blk"] <= 1 + EPS
              and 1 - EPS <= r["union_factor_blk"] <= n + EPS
              and -EPS <= r["implied_overlap_blk"] <= 1 + EPS
              and -EPS <= r["prefix_mass_in_topk"] <= 1 + EPS
              # k tokens cover at least ceil(k/B) blocks and at most k blocks (rounded to 0.1 in the CSV)
              and math.ceil(k / B) - 0.05 <= r["blocks_per_sibling"] <= k + 0.05
              and 1 <= r["n_distinct"] <= n)
        if ok and "union_factor_blk_mid" in r:  # columns added after overlap_main; absent in older outputs
            mid = [r[m] for m in ("jaccard_blk_mid", "union_factor_blk_mid", "core_frac_blk", "edge_mass")]
            ok = (not any(math.isnan(v) or math.isinf(v) for v in mid)
                  and -EPS <= r["jaccard_blk_mid"] <= 1 + EPS
                  # 0 when every pick sat on the edges
                  and (r["union_factor_blk_mid"] == 0 or 1 - EPS <= r["union_factor_blk_mid"] <= n + EPS)
                  and -EPS <= r["core_frac_blk"] <= 1 + EPS and -EPS <= r["edge_mass"] <= 1 + EPS)
        if ok and "union_factor_tok" in r:  # added after overlap_groups' first run
            v = r["union_factor_tok"]
            ok = not (math.isnan(v) or math.isinf(v)) and 1 - EPS <= v <= n + EPS
        if not ok:
            bad_rows += 1
    if bad_rows:
        err(f"{bad_rows}/{len(rows)} rows have NaN or out-of-range metrics")

    if rows:
        last = max(r["step"] for r in rows)
        final_distinct = min(r["n_distinct"] for r in rows if r["step"] == last)
        if last >= 4 and final_distinct == 1:
            out.append(("warn", f"all {n} siblings generated identical text through step {int(last)} "
                                f"(sampling not diverging?)"))

    if samples is not None:
        P = samples.get("prefix_tokens")
        if P is not None and k > P:
            err(f"top-k {k} exceeds the shared prefix ({P} tokens)")
        if P is not None and P < cfg.prefix_tokens * 0.5:
            out.append(("warn", f"shared prefix is {P} tokens, well below prefix_tokens={cfg.prefix_tokens} "
                                f"(document too short?)"))
        if len(samples.get("samples") or []) != n:
            err(f"expected {n} samples, found {len(samples.get('samples') or [])}")
        if cfg.workload == "many_questions":
            qs = samples.get("questions") or []
            if len(set(qs)) != n:
                err(f"many_questions run has {len(set(qs))} distinct questions for {n} siblings")
            if not samples.get("suffix_tokens"):
                err("many_questions run has no per-sibling suffix")
        perf = samples.get("perf") or {}
        per_batch = min(getattr(cfg, "sibling_batch", 0) or n, n)  # siblings decoded together
        if perf.get("kv_copy_factor") and abs(perf["kv_copy_factor"] - per_batch) > 0.5:
            out.append(("warn", f"KV copy factor {perf['kv_copy_factor']} != siblings per batch {per_batch}"))
    return out
