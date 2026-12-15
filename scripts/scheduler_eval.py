"""Score the SibylKV scheduler (and fixed policies) against measured ground truth: speed, memory fit, accuracy.

  python scripts/scheduler_eval.py \\
      --kernels results/bench_kernels/a5000_*k_shared_graphs_*.csv --sharded results/bench_sharded/<2/4-GPU>.csv \\
      --fit-mem results/scheduler/fit_a5000.jsonl --accuracy-grid results/scheduler/accuracy_grid_a5000.json \\
      --fit results/scheduler/fit_a5000_256k.json --cluster a5000x4 --budget 1.0 --method sibyl_fi_union \\
      --bits fp8:9.08,int4_kc:5.84 --page 64 --where graphs=yes --out results/scheduler/eval_<name>.json

File formats: docs/superpowers/plans/2026-12-01-quant-scheduler.md, "Step 1".

Ground truth, per document (prefix_len, siblings) and option (precision p, gpus d):
  fits             memory JSONL row (same prefix within 5%, same siblings, p, d): its "fits"; several rows -> False if
                   any says False. No row -> None ("unknown"), never treated as fitting. Rows carry "prefill"
                   ("bf16" | "quant", absent = "bf16"): a quantized option uses its "quant" rows when any exist,
                   else its bf16-prefill rows and is flagged "bf16_prefill" (that peak includes a BF16 prefill, so
                   it understates what quantization saves). The option records prefill, bf16_prefill and the rows'
                   measured prefix_store_gib / decode_peak_gib when present.
  ms_per_step      median per-layer ms of the matching speed rows x num_layers (28 for Qwen2.5-7B-1M). Rows match on
                   prefix (5%), siblings, --method, kv_dtype, and (sharded) world == d and --collective; --where and
                   --page filter rows further. Per-layer ms: kernels (d = 1) total_ms (= select + attention);
                   sharded (d > 1) total_ms + select_ms + select_comm_ms (flag "sharded_ms_excludes_selection" when a
                   row has no selection columns). kv_dtype: bf16 -> bf16; fp8 -> fp8_token_head rows if any, else fp8;
                   int4* -> rows of that dtype if any, else ESTIMATED as fp8 ms x bytes(int4*)/bytes(fp8) (flag
                   "speed_estimated_from_fp8"). No rows -> None (flag "speed_missing"), never zero.
  gpu_ms_per_step  ms_per_step x d.
  accuracy_drop    grid[prefix][p]["needle_drop"] (points vs bf16); bf16 is 0 by definition when absent. If the grid
                   has no entry within 5% of the prefix, the nearest measured prefix that has p is used (flag
                   "accuracy_nearest_prefix"); none at all -> None.
  feasible         fits is True and accuracy_drop <= --budget and ms_per_step is known.
  best[objective]  the feasible option with the least objective (latency: ms_per_step; gpu_time: gpu_ms_per_step);
                   ties -> fewer GPUs, then more effective bits (bf16 > fp8 > int4). None if nothing is feasible.

Policies: "scheduler" (Scheduler with that objective, cost model = fit JSON's fitted terms on the --cluster topology,
as scripts/scheduler_policies.py builds it; per-document accuracy_drop from the grid) and the fixed always-1gpu,
always-split-bf16 (bf16 on all GPUs), uniform-fp8, uniform-int4. Each pick is scored per objective:
  mistakes   "does_not_fit" (memory says it does not fit) and/or "over_budget" (grid drop > budget)
  regret     measured objective(pick) / objective(best) - 1, only when the pick is feasible and a best exists;
             otherwise None with the reason in notes (fit_unknown, accuracy_unknown, speed_unknown, no_feasible_best)
  exact_best pick == best option
  declined   the policy raised DoesNotFit (counted as does_not_fit_declined in the summary)
Summary per policy: mean / worst regret over scored documents, exact-best count, mistakes (documents with any),
measured_not_fit, over_budget, does_not_fit_declined, unknown (picks whose feasibility could not be established).

Example (measured on RTX A5000s, Qwen2.5-7B-1M): 256K bf16 does not fit on 2 GPUs and fits on 4 (peak 16.7 GiB/GPU);
128K bf16 fits on 2 (14.9 GiB). Real prefix store with layers 0/1/27 kept bf16: 57,344 / 32,544 / 20,944 bytes per
token for bf16 / fp8 / int4_kc -> 16 / 9.08 / 5.84 effective bits (hence --bits fp8:9.08,int4_kc:5.84). Needle at 64K
(topk_blk, k=1/32, page 64, scripts/build_accuracy_grid.py, seeds 0-1): bf16 0.938, fp8 0.938, int4_kc 0.875 -> drops
0, 0, 6.25 points, so at --budget 1.0 int4_kc is never the best option at 64K and uniform-int4 is an over_budget
mistake there.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from sibylkv import quant  # noqa: E402
from sibylkv.scheduler import (  # noqa: E402
    AlwaysOneGPU, AlwaysSplit, DoesNotFit, GroupFeatures, Scheduler, UniformQuant)
import scheduler_policies as SP  # noqa: E402

PREFIX_TOL = 0.05                       # prefix lengths within 5% are the same document size
FP8_DTYPES = ("fp8_token_head", "fp8")  # preference order for fp8 speed rows
OBJECTIVES = ("latency", "gpu_time")
OBJ_KEY = {"latency": "ms_per_step", "gpu_time": "gpu_ms_per_step"}


# ------------------------------------------------------------------------------------------------ helpers

def same_prefix(a, b, tol=PREFIX_TOL) -> bool:
    return abs(int(a) - int(b)) <= tol * max(int(a), int(b))


def _float(x):
    if x is None:
        return None
    x = str(x).strip()
    if x == "" or x.lower() in ("nan", "none", "n/a"):
        return None
    return float(x)


def aliases(p: str) -> tuple:
    """Names a precision may appear under in the memory/accuracy files."""
    if p.startswith("int4"):
        return (p,) + tuple(a for a in ("int4_kc", "int4") if a != p)
    return (p,)


def apply_bits(spec: str | None):
    """--bits 'fp8:9.08,int4_kc:5.84': patch quant.EFFECTIVE_BITS / BYTES_PER_ELEM in place (shared with the
    scheduler), as scripts/scheduler_policies.py does. Returns the saved tables for restore_bits."""
    saved = dict(quant.EFFECTIVE_BITS), dict(quant.BYTES_PER_ELEM)
    for part in (spec or "").split(","):
        if part.strip():
            name, bits = part.split(":")
            quant.EFFECTIVE_BITS[name.strip()] = float(bits)
            quant.BYTES_PER_ELEM[name.strip()] = float(bits) / 8
    return saved


def restore_bits(saved):
    quant.EFFECTIVE_BITS.clear(); quant.EFFECTIVE_BITS.update(saved[0])
    quant.BYTES_PER_ELEM.clear(); quant.BYTES_PER_ELEM.update(saved[1])


# ------------------------------------------------------------------------------------------------ inputs

def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _keep(raw, where, page):
    for col, val in where:
        if col in raw and raw[col] != val:
            return False
    if page is not None and "page" in raw and raw["page"] not in ("", None) and int(float(raw["page"])) != page:
        return False
    return True


def read_speed(kernels, sharded, where=(), page=None) -> list[dict]:
    """Normalized speed rows: {gpus, prefix_len, siblings, method, kv_dtype, collective, ms (per layer), has_select}.
    Columns absent in older CSVs default to kv_dtype bf16 and (sharded) method sibyl."""
    out = []
    for path in kernels or []:
        for r in _read_csv(path):
            if not _keep(r, where, page) or _float(r.get("total_ms")) is None:
                continue
            out.append(dict(gpus=1, prefix_len=int(r["prefix_len"]), siblings=int(r["siblings"]),
                            method=r.get("method") or "sibyl", kv_dtype=r.get("kv_dtype") or "bf16",
                            collective=None, ms=_float(r["total_ms"]), has_select=True, source=str(path)))
    for path in sharded or []:
        for r in _read_csv(path):
            if not _keep(r, where, page) or _float(r.get("total_ms")) is None:
                continue
            sel, comm = _float(r.get("select_ms")), _float(r.get("select_comm_ms"))
            out.append(dict(gpus=int(r["world"]), prefix_len=int(r["prefix_len"]), siblings=int(r["siblings"]),
                            method=r.get("method") or "sibyl", kv_dtype=r.get("kv_dtype") or "bf16",
                            collective=r.get("collective") or None,
                            ms=_float(r["total_ms"]) + (sel or 0.0) + (comm or 0.0),
                            has_select=sel is not None, source=str(path)))
    return out


def read_memory(path) -> list[dict]:
    if not path:
        return []
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def read_grid(path) -> dict:
    """{prefix_len int: {precision: {...}}}; keys starting with '_' are metadata."""
    if not path:
        return {}
    raw = json.loads(pathlib.Path(path).read_text())
    return {int(k): v for k, v in raw.items() if not str(k).startswith("_")}


def list_documents(speed, memory, docs_arg=None) -> list[tuple]:
    """(prefix_len, siblings) pairs: --docs if given, else every pair in the speed rows then the memory rows,
    prefixes within 5% merged (the first one seen, i.e. a speed row's, names the document)."""
    if docs_arg:
        out = []
        for item in docs_arg.split(","):
            if item.strip():
                P, _, n = item.partition(":")
                out.append((int(P), int(n)))
        return out
    docs = []
    for r in list(speed) + list(memory):
        P, n = int(r["prefix_len"]), int(r["siblings"])
        if not any(n == m and same_prefix(P, Q) for Q, m in docs):
            docs.append((P, n))
    return sorted(docs)


# ------------------------------------------------------------------------------------------------ ground truth

def _max_field(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return max(vals) if vals else None


def _fit_lookup(memory, P, n, p, d) -> dict:
    """Memory ground truth for one option: fits, peak_gib, errors, prefill, bf16_prefill, prefix_store_gib,
    decode_peak_gib. A quantized precision uses its prefill "quant" rows when any exist for (P, n, p, d), else its
    bf16-prefill rows (prefill absent = "bf16"), then bf16_prefill is True: the peak includes a BF16 prefill, so
    it understates what quantization saves. bf16 uses its bf16-prefill rows."""
    rows = [r for r in memory if int(r["siblings"]) == n and int(r["gpus"]) == d
            and same_prefix(r["prefix_len"], P) and r.get("precision") in aliases(p)]
    for a in aliases(p):                       # exact name first, alias only if the exact name has no rows
        hit = [r for r in rows if r["precision"] == a]
        if hit:
            rows = hit
            break
    quant_rows = [r for r in rows if r.get("prefill") == "quant"]
    prefill = None
    if p != "bf16" and quant_rows:
        rows, prefill = quant_rows, "quant"
    else:
        rows = [r for r in rows if (r.get("prefill") or "bf16") == "bf16"]
        prefill = "bf16" if rows else None
    out = dict(fits=None, peak_gib=None, errors=[r.get("error") for r in rows if r.get("error")],
               prefill=prefill, bf16_prefill=p != "bf16" and prefill == "bf16",
               prefix_store_gib=_max_field(rows, "prefix_store_gib"),
               decode_peak_gib=_max_field(rows, "decode_peak_gib"))
    if not rows or any(r.get("fits") is None for r in rows):
        return out
    out.update(fits=all(bool(r["fits"]) for r in rows), peak_gib=_max_field(rows, "peak_gib"))
    return out


def _speed_lookup(speed, P, n, d, dtype, method, collective):
    rows = [r for r in speed if r["gpus"] == d and r["siblings"] == n and r["kv_dtype"] == dtype
            and r["method"] == method and same_prefix(r["prefix_len"], P)
            and (d == 1 or collective is None or r["collective"] in (None, collective))]
    return rows


def _speed(speed, P, n, d, p, method, collective, num_layers):
    """(ms_per_step or None, kv_dtype used, flags)."""
    if p == "bf16":
        dtypes = ("bf16",)
    elif p.startswith("fp8"):
        dtypes = FP8_DTYPES if p == "fp8" else (p,)
    else:
        dtypes = aliases(p)
    for dt in dtypes:
        rows = _speed_lookup(speed, P, n, d, dt, method, collective)
        if rows:
            flags = [] if all(r["has_select"] for r in rows) else ["sharded_ms_excludes_selection"]
            return statistics.median(r["ms"] for r in rows) * num_layers, dt, flags
    if p.startswith("int4"):
        ms8, dt8, flags = _speed(speed, P, n, d, "fp8", method, collective, num_layers)
        if ms8 is not None:
            ratio = quant.BYTES_PER_ELEM[p] / quant.BYTES_PER_ELEM["fp8"]
            return ms8 * ratio, f"{dt8} x {ratio:.3f}", flags + ["speed_estimated_from_fp8"]
    return None, None, ["speed_missing"]


def _accuracy(grid, P, p):
    """(drop or None, prefix used or None, flags)."""
    exact = [Q for Q in grid if same_prefix(Q, P)]
    for Q in exact:
        for a in aliases(p):
            if a in grid[Q] and grid[Q][a].get("needle_drop") is not None:
                return float(grid[Q][a]["needle_drop"]), Q, []
    if p == "bf16":
        return 0.0, None, []                   # the drop is measured against bf16
    near = sorted((abs(math.log(Q / P)), Q) for Q in grid
                  if any(a in grid[Q] and grid[Q][a].get("needle_drop") is not None for a in aliases(p)))
    if near:
        Q = near[0][1]
        a = next(a for a in aliases(p) if a in grid[Q] and grid[Q][a].get("needle_drop") is not None)
        return float(grid[Q][a]["needle_drop"]), Q, ["accuracy_nearest_prefix"]
    return None, None, ["accuracy_missing"]


def ground_truth(doc, precisions, gpu_options, speed, memory, grid, method, collective, num_layers):
    P, n = doc
    opts = []
    for p in precisions:
        for d in gpu_options:
            fit = _fit_lookup(memory, P, n, p, d)
            fits = fit["fits"]
            ms, dt, sflags = _speed(speed, P, n, d, p, method, collective, num_layers)
            drop, accP, aflags = _accuracy(grid, P, p)
            flags = ((["fit_unknown"] if fits is None else []) + (["bf16_prefill"] if fit["bf16_prefill"] else [])
                     + sflags + aflags)
            opts.append(dict(precision=p, gpus=d, fits=fits, peak_gib=fit["peak_gib"], errors=fit["errors"],
                             prefill=fit["prefill"], bf16_prefill=fit["bf16_prefill"],
                             prefix_store_gib=fit["prefix_store_gib"], decode_peak_gib=fit["decode_peak_gib"],
                             ms_per_step=ms, gpu_ms_per_step=None if ms is None else ms * d,
                             speed_kv_dtype=dt, speed_estimated="speed_estimated_from_fp8" in flags,
                             accuracy_drop=drop, accuracy_prefix_len=accP, flags=flags))
    return opts


def feasible(o, budget) -> bool:
    return (o.get("fits") is True and o.get("accuracy_drop") is not None and o["accuracy_drop"] <= budget
            and o.get("ms_per_step") is not None)


def _tie_key(o, objective):
    return (round(o[OBJ_KEY[objective]], 9), o["gpus"], -quant.EFFECTIVE_BITS.get(o["precision"], 0.0))


def best_option(options, objective, budget):
    cands = [o for o in options if feasible(o, budget)]
    return min(cands, key=lambda o: _tie_key(o, objective)) if cands else None


# ------------------------------------------------------------------------------------------------ policies

def make_policies(m, c, objective, precisions):
    pols = {"scheduler": Scheduler(m, c, objective),
            "always-1gpu": AlwaysOneGPU(m, c, objective),
            "always-split-bf16": AlwaysSplit(m, c, objective)}
    fp8 = next((p for p in precisions if p == "fp8"), None)
    int4 = next((p for p in precisions if p.startswith("int4")), None)
    if fp8:
        pols["uniform-fp8"] = UniformQuant(fp8, model=m, cluster=c, objective=objective)
    if int4:
        pols["uniform-int4"] = UniformQuant(int4, model=m, cluster=c, objective=objective)
    return pols


def score_pick(dec, options, best, objective, budget):
    """dec: (precision, gpus) or None if the policy declined (DoesNotFit)."""
    key = OBJ_KEY[objective]
    if dec is None:
        return dict(precision=None, gpus=None, declined=True, ms_per_step=None, gpu_ms_per_step=None,
                    regret=None, exact_best=False, mistakes=[],
                    notes=["declined_but_feasible_exists"] if best else ["declined_none_feasible"])
    p, d = dec
    o = next((x for x in options if x["precision"] == p and x["gpus"] == d), None)
    out = dict(precision=p, gpus=d, declined=False, mistakes=[], notes=[], regret=None,
               exact_best=best is not None and (best["precision"], best["gpus"]) == (p, d))
    if o is None:
        out.update(ms_per_step=None, gpu_ms_per_step=None, notes=["option_not_in_grid"])
        return out
    out.update(ms_per_step=o["ms_per_step"], gpu_ms_per_step=o["gpu_ms_per_step"],
               accuracy_drop=o["accuracy_drop"], speed_estimated=o["speed_estimated"])
    if o["fits"] is False:
        out["mistakes"].append("does_not_fit")
    if o["accuracy_drop"] is not None and o["accuracy_drop"] > budget:
        out["mistakes"].append("over_budget")
    if o["fits"] is None:
        out["notes"].append("fit_unknown")
    if o["accuracy_drop"] is None:
        out["notes"].append("accuracy_unknown")
    if o["ms_per_step"] is None:
        out["notes"].append("speed_unknown")
    if best is None:
        out["notes"].append("no_feasible_best")
    if not out["mistakes"] and feasible(o, budget) and best is not None:
        out["regret"] = o[key] / best[key] - 1.0 if best[key] > 0 else (0.0 if o[key] == 0 else math.inf)
    return out


def summarize(picks):
    scored = [s["regret"] for s in picks if s["regret"] is not None]
    return dict(
        documents=len(picks), scored=len(scored),
        mean_regret=statistics.fmean(scored) if scored else None,
        worst_regret=max(scored) if scored else None,
        exact_best=sum(s["exact_best"] for s in picks),
        mistakes=sum(bool(s["mistakes"]) for s in picks),
        measured_not_fit=sum("does_not_fit" in s["mistakes"] for s in picks),
        over_budget=sum("over_budget" in s["mistakes"] for s in picks),
        does_not_fit_declined=sum(s["declined"] for s in picks),
        unknown=sum(1 for s in picks if not s["declined"] and not s["mistakes"] and s["regret"] is None
                    and any(x in s["notes"] for x in ("fit_unknown", "accuracy_unknown", "speed_unknown",
                                                      "option_not_in_grid"))),
    )


# ------------------------------------------------------------------------------------------------ CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", nargs="*", default=[], help="bench_kernels CSV(s): 1-GPU speed")
    ap.add_argument("--sharded", nargs="*", default=[], help="bench_sharded CSV(s): 2/4-GPU speed")
    ap.add_argument("--fit-mem", default=None, help="memory JSONL (results/scheduler/fit_<gpu>.jsonl)")
    ap.add_argument("--accuracy-grid", default=None, help="accuracy grid JSON (accuracy_grid_<gpu>.json)")
    ap.add_argument("--fit", required=True, help="cost-model fit JSON from scripts/fit_scheduler.py")
    ap.add_argument("--cluster", default="a5000x4", choices=sorted(SP.CLUSTERS))
    ap.add_argument("--budget", type=float, default=1.0, help="max accuracy drop (needle points)")
    ap.add_argument("--objective", default="both", choices=["both", *OBJECTIVES])
    ap.add_argument("--method", default="sibyl", choices=["sibyl", "sibyl_fi_union"],
                    help="whose timings count: Triton sibyl or FlashInfer sibyl_fi_union")
    ap.add_argument("--collective", default="allgather", help="sharded rows' collective (rows without one pass)")
    ap.add_argument("--precisions", default="bf16,fp8,int4_kc", help="options' precisions")
    ap.add_argument("--bits", default=None, help="effective bits override, e.g. 'fp8:9.08,int4_kc:5.84' "
                         "(measured real store, Qwen2.5-7B-1M, layers 0/1/27 bf16)")
    ap.add_argument("--page", type=int, default=None,
                    help="page-level selection page size: scheduler GroupFeatures.page, and keep only speed rows "
                         "with this page")
    ap.add_argument("--where", action="append", default=[],
                    help="keep only speed rows with col=val where the CSV has that column (repeatable), "
                         "e.g. --where graphs=yes --where select=pages")
    ap.add_argument("--docs", default=None, help="prefix_len:siblings,... (default: every pair measured)")
    ap.add_argument("--topk", type=float, default=None, help="scheduler topk; default: the fit grid's")
    ap.add_argument("--out", default=None, help="default results/scheduler/eval_<fit stem>.json")
    return ap.parse_args(argv)


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def _fits_str(f):
    return "unknown" if f is None else ("yes" if f else "NO")


def _pick_str(s):
    if s["declined"]:
        return "does not fit (declined)"
    return f"{s['precision']}x{s['gpus']}"


def evaluate(a):
    fit = json.loads(pathlib.Path(a.fit).read_text())
    m = SP.MODELS[fit.get("model", "qwen25_7b_1m")]
    c = SP.build_cluster(fit, SP.CLUSTERS[a.cluster])
    precisions = [p.strip() for p in a.precisions.split(",") if p.strip()]
    for p in precisions:
        if p not in quant.PRECISIONS:
            raise SystemExit(f"unknown precision {p!r}; expected one of {quant.PRECISIONS}")
    gpu_options = [d for d in c.shard_options if d <= c.num_gpus]
    where = [tuple(w.split("=", 1)) for w in a.where]
    speed = read_speed(a.kernels, a.sharded, where, a.page)
    memory = read_memory(a.fit_mem)
    grid = read_grid(a.accuracy_grid)
    docs = list_documents(speed, memory, a.docs)
    objectives = OBJECTIVES if a.objective == "both" else (a.objective,)
    fgrid = fit.get("grid", {})
    topk = a.topk or fgrid.get("topk") or SP.DEFAULT_TOPK

    documents = []
    for doc in docs:
        P, n = doc
        opts = ground_truth(doc, precisions, gpu_options, speed, memory, grid, a.method, a.collective, m.num_layers)
        drops = {o["precision"]: o["accuracy_drop"] for o in opts if o["accuracy_drop"] is not None}
        overlap = fgrid.get("measured_overlap", {}).get(str(n), SP.DEFAULT_OVERLAP)
        g = GroupFeatures(n_siblings=n, prefix_len=P, topk=topk, overlap=overlap, page=a.page,
                          accuracy_drop=drops, accuracy_budget=a.budget)
        best, picks = {}, {}
        for obj in objectives:
            best[obj] = best_option(opts, obj, a.budget)
            picks[obj] = {}
            for name, pol in make_policies(m, c, obj, precisions).items():
                try:
                    dec = pol.decide(g)
                    dec = (dec.precision, dec.shards)
                except DoesNotFit:
                    dec = None
                picks[obj][name] = score_pick(dec, opts, best[obj], obj, a.budget)
        documents.append(dict(prefix_len=P, siblings=n, overlap=overlap, options=opts, best=best, picks=picks))

    summary = {obj: {name: summarize([d["picks"][obj][name] for d in documents])
                     for name in (documents[0]["picks"][obj] if documents else {})} for obj in objectives}
    return dict(fit=a.fit, cluster_preset=a.cluster, cluster=dataclasses.asdict(c), model=fit.get("model"),
                kernels=a.kernels, sharded=a.sharded, fit_mem=a.fit_mem, accuracy_grid=a.accuracy_grid,
                method=a.method, collective=a.collective, budget=a.budget, page=a.page, where=a.where,
                precisions=precisions, bits={p: quant.EFFECTIVE_BITS[p] for p in precisions}, topk=topk,
                num_layers=m.num_layers, objectives=list(objectives), documents=documents, summary=summary)


def report(res):
    print(f"fit {res['fit']}  cluster {res['cluster_preset']}  method {res['method']}  budget {res['budget']} pts  "
          f"bits {res['bits']}")
    if not res["documents"]:
        print("no documents: no speed or memory rows matched")
    for d in res["documents"]:
        print(f"\n=== {d['prefix_len']} tokens x {d['siblings']} siblings ===")
        print(f"  {'prec':>8} {'GPUs':>4} {'fits':>7} {'peak GiB':>8} {'ms/step':>9} {'GPU-ms':>9} {'drop':>5}  flags")
        for o in d["options"]:
            print(f"  {o['precision']:>8} {o['gpus']:>4} {_fits_str(o['fits']):>7} {_fmt(o['peak_gib'], '8.1f'):>8} "
                  f"{_fmt(o['ms_per_step'], '9.3f'):>9} {_fmt(o['gpu_ms_per_step'], '9.3f'):>9} "
                  f"{_fmt(o['accuracy_drop'], '5.1f'):>5}  {','.join(o['flags'])}")
        for obj in res["objectives"]:
            b = d["best"][obj]
            print(f"  [{obj}] best: " + ("none feasible (measured)" if b is None else
                                         f"{b['precision']}x{b['gpus']} {b[OBJ_KEY[obj]]:.3f} ms"))
            for name, s in d["picks"][obj].items():
                status = ",".join(s["mistakes"] + s["notes"]) or "ok"
                print(f"    {name:>18}: {_pick_str(s):>24}  regret {_fmt(s['regret'], '6.3f'):>6}"
                      f"{'  exact' if s['exact_best'] else ''}  [{status}]")
    print("\nsummary")
    for obj, pols in res["summary"].items():
        print(f"  [{obj}]  {'policy':>18} {'mean regret':>11} {'worst':>7} {'exact':>5} {'mistakes':>8} "
              f"{'not fit':>7} {'budget':>6} {'declined':>8} {'unknown':>7}")
        for name, s in pols.items():
            print(f"  {'':>{len(obj) + 3}} {name:>18} {_fmt(s['mean_regret'], '11.3f'):>11} "
                  f"{_fmt(s['worst_regret'], '7.3f'):>7} {s['exact_best']:>5} {s['mistakes']:>8} "
                  f"{s['measured_not_fit']:>7} {s['over_budget']:>6} {s['does_not_fit_declined']:>8} "
                  f"{s['unknown']:>7}   (of {s['documents']}, {s['scored']} scored)")


def main(argv=None):
    a = parse_args(argv)
    saved = apply_bits(a.bits)
    try:
        res = evaluate(a)
    finally:
        restore_bits(saved)
    report(res)
    out = pathlib.Path(a.out or f"results/scheduler/eval_{pathlib.Path(a.fit).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {out}")
    return json.loads(out.read_text())


if __name__ == "__main__":
    main()
