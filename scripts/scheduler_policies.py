"""Compare scheduler policies on a workload of sibling groups, using a fitted cost model and a measured accuracy table.

  python scripts/scheduler_policies.py --fit results/scheduler/fit_a5000_pages_graphs.json \\
      --accuracy results/scheduler/accuracy_a5000.json --workload "32768:4,65536:4,131072:4,262144:4" \\
      --siblings 16 --cluster a5000x4 --budget 1.0 [--out results/scheduler/policies_<name>.json]

The fit JSON (scripts/fit_scheduler.py) supplies the fitted cost terms (select_*, attn_fixed_s, fetch_bw,
merge_fixed_s, link terms) and the model; --cluster supplies the topology (GPU count, memory, shard options),
so a fit from 2 GPUs can be run on 4. The accuracy table is {precision: {"needle_drop": points, "kl": ...}};
precisions missing from it are never chosen by the scheduler. Per policy and prefix length it prints GPUs,
precision, est ms/step (attention side, all layers), accuracy drop, or "does not fit", then totals.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sibylkv.scheduler import (  # noqa: E402
    A5000_X2, A5000_X4, LLAMA_31_8B, QWEN25_7B_1M, AlwaysOneGPU, AlwaysSplit, ClusterSpec, DoesNotFit,
    GroupFeatures, Scheduler, UniformQuant, load_accuracy_table)

MODELS = {"qwen25_7b_1m": QWEN25_7B_1M, "llama31_8b": LLAMA_31_8B}
CLUSTERS = {"a5000x2": A5000_X2, "a5000x4": A5000_X4, "default": ClusterSpec()}
TOPOLOGY = ("num_gpus", "gpu_mem_bytes", "mem_reserve", "shard_options")
DEFAULT_OVERLAP = 0.7
DEFAULT_TOPK = 2048


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", required=True, help="fit JSON from scripts/fit_scheduler.py")
    ap.add_argument("--accuracy", required=True, help='{precision: {"needle_drop": pts, "kl": x}} JSON')
    ap.add_argument("--workload", default="32768:4,65536:4,131072:4,262144:4", help="prefix_len:count,...")
    ap.add_argument("--siblings", type=int, default=16)
    ap.add_argument("--cluster", default="a5000x4", choices=sorted(CLUSTERS))
    ap.add_argument("--budget", type=float, default=1.0, help="max accuracy drop (needle points)")
    ap.add_argument("--topk", type=float, default=None, help="tokens per sibling; default: the fit grid's topk")
    ap.add_argument("--overlap", type=float, default=None,
                    help="sibling top-k overlap; default: the fit's measured overlap for --siblings, else 0.7")
    ap.add_argument("--page", type=int, default=None,
                    help="page size of page-level selection (shards exchange page candidates, not tokens)")
    ap.add_argument("--bits", default=None,
                    help="override effective bits per precision, e.g. 'fp8:9.08,int4:5.56' for mixed-precision "
                         "variants (layers kept in BF16 raise the average)")
    ap.add_argument("--out", default=None, help="default results/scheduler/policies_<fit stem>.json")
    return ap.parse_args(argv)


def parse_workload(s: str):
    out = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        P, _, n = item.partition(":")
        out.append((int(P), int(n or 1)))
    if not out:
        raise SystemExit("empty --workload")
    return out


def build_cluster(fit: dict, preset: ClusterSpec) -> ClusterSpec:
    """Fitted cost terms from the fit JSON, topology from the preset."""
    fields = {f.name for f in dataclasses.fields(ClusterSpec)}
    fitted = {k: v for k, v in fit.get("cluster", {}).items() if k in fields and k not in TOPOLOGY}
    return dataclasses.replace(preset, **fitted)


def policies(m, c):
    return {
        "scheduler-latency": Scheduler(m, c, "latency"),
        "scheduler-gpu_time": Scheduler(m, c, "gpu_time"),
        "always-1gpu": AlwaysOneGPU(m, c),          # bf16 if it fits on one GPU, else quantize (within budget)
        "always-split-bf16": AlwaysSplit(m, c),     # bf16 on every GPU
        "uniform-fp8": UniformQuant("fp8", model=m, cluster=c),    # fewest GPUs at fp8, ignores the budget
        "uniform-int4": UniformQuant("int4", model=m, cluster=c),  # fewest GPUs at int4, ignores the budget
    }


def run_policy(pol, groups, acc):
    rows = []
    for P, count, g in groups:
        try:
            dec = pol.decide(g)
        except DoesNotFit as e:
            rows.append(dict(prefix_len=P, count=count, fits=False, shards=None, precision=None,
                             est_ms_per_step=None, gpu_ms_per_step=None, accuracy_drop=None, reason=str(e)))
            continue
        ms = dec.est_step_s * 1e3
        rows.append(dict(prefix_len=P, count=count, fits=True, shards=dec.shards, precision=dec.precision,
                         est_ms_per_step=ms, gpu_ms_per_step=ms * dec.shards,
                         accuracy_drop=acc.get(dec.precision), reason=dec.reason))
    fits = [r for r in rows if r["fits"]]
    n_fit = sum(r["count"] for r in fits)
    measured = [r for r in fits if r["accuracy_drop"] is not None]
    n_meas = sum(r["count"] for r in measured)
    totals = dict(
        groups=sum(r["count"] for r in rows),
        groups_not_fit=sum(r["count"] for r in rows if not r["fits"]),
        mean_gpu_ms_per_step=sum(r["gpu_ms_per_step"] * r["count"] for r in fits) / n_fit if n_fit else None,
        mean_ms_per_step=sum(r["est_ms_per_step"] * r["count"] for r in fits) / n_fit if n_fit else None,
        mean_accuracy_drop=(sum(r["accuracy_drop"] * r["count"] for r in measured) / n_meas
                            if n_meas else None),
        groups_unmeasured_accuracy=n_fit - n_meas,
    )
    return dict(rows=rows, totals=totals)


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def main(argv=None):
    a = parse_args(argv)
    if a.bits:                                   # BYTES_PER_ELEM is shared with sibylkv.scheduler: patch in place
        from sibylkv.quant import BYTES_PER_ELEM, EFFECTIVE_BITS
        for part in a.bits.split(","):
            name, bits = part.split(":")
            EFFECTIVE_BITS[name] = float(bits)
            BYTES_PER_ELEM[name] = float(bits) / 8
    fit = json.loads(pathlib.Path(a.fit).read_text())
    acc = load_accuracy_table(a.accuracy)
    m = MODELS[fit.get("model", "qwen25_7b_1m")]
    c = build_cluster(fit, CLUSTERS[a.cluster])
    grid = fit.get("grid", {})
    topk = a.topk or grid.get("topk") or DEFAULT_TOPK
    overlap = a.overlap if a.overlap is not None else \
        grid.get("measured_overlap", {}).get(str(a.siblings), DEFAULT_OVERLAP)
    workload = parse_workload(a.workload)
    groups = [(P, n, GroupFeatures(n_siblings=a.siblings, prefix_len=P, topk=topk, overlap=overlap, page=a.page,
                                   accuracy_drop=dict(acc), accuracy_budget=a.budget)) for P, n in workload]

    print(f"fit {a.fit} ({fit.get('gpu', '?')})  model {fit.get('model', 'qwen25_7b_1m')}  cluster {a.cluster} "
          f"({c.num_gpus} GPUs x {c.gpu_mem_bytes / 1e9:.0f} GB)")
    print(f"siblings {a.siblings}  topk {topk:.0f}  overlap {overlap:.3f}  budget {a.budget} pts  "
          f"accuracy drop {acc}")
    results = {}
    for name, pol in policies(m, c).items():
        res = run_policy(pol, groups, acc)
        results[name] = res
        print(f"\n{name}")
        print(f"  {'prefix':>8} {'n':>3} | {'GPUs':>4} {'prec':>5} {'ms/step':>8} {'GPU-ms':>8} {'acc drop':>8}")
        for r in res["rows"]:
            head = f"  {r['prefix_len'] // 1024:>7}K {r['count']:>3} | "
            if not r["fits"]:
                print(head + "does not fit")
            else:
                print(head + f"{r['shards']:>4} {r['precision']:>5} {r['est_ms_per_step']:8.3f} "
                      f"{r['gpu_ms_per_step']:8.3f} {_fmt(r['accuracy_drop'], '8.2f'):>8}")
        t = res["totals"]
        print(f"  totals: mean GPU-ms/step {_fmt(t['mean_gpu_ms_per_step'], '.3f')}  "
              f"did not fit {t['groups_not_fit']}/{t['groups']}  "
              f"mean accuracy drop {_fmt(t['mean_accuracy_drop'], '.2f')}"
              + (f"  ({t['groups_unmeasured_accuracy']} groups at an unmeasured precision)"
                 if t["groups_unmeasured_accuracy"] else ""))

    out = pathlib.Path(a.out or f"results/scheduler/policies_{pathlib.Path(a.fit).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(fit=a.fit, accuracy=a.accuracy, accuracy_drop=acc, workload=a.workload, siblings=a.siblings,
                  topk=topk, overlap=overlap, cluster_preset=a.cluster, cluster=dataclasses.asdict(c),
                  budget=a.budget, model=fit.get("model", "qwen25_7b_1m"), policies=results)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}")
    return json.loads(json.dumps(result))


if __name__ == "__main__":
    main()
