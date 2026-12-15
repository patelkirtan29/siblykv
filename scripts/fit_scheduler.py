"""Fit the SibylKV scheduler's cost model from measured CSVs, validate it, and run it on a grid.

  python scripts/fit_scheduler.py --kernels results/bench_kernels/NVIDIA_RTX_A5000.csv \
      [--sharded results/bench_sharded/NVIDIA_RTX_A5000_2.csv] [--out results/scheduler/fit_<gpu>.json]

Fits (sibylkv.scheduler_fit): attention fixed cost + fetch bandwidth and selection fixed + per-sibling cost from
the kernel CSV's sibyl rows; link latency/bandwidth and merge cost from the sharding CSV (if given; otherwise the
cluster preset's link placeholders stay). Validation predicts every sibyl row's total_ms through step_cost.
The grid runs Scheduler (latency, gpu_time) against AlwaysOneGPU and AlwaysSplit, BF16 only (FP8/INT4 accuracy
is unmeasured, so those precisions are not allowed).
"""
import argparse
import json
import os
import pathlib
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.scheduler import (  # noqa: E402
    A5000_X2, LLAMA_31_8B, QWEN25_7B_1M, AlwaysOneGPU, AlwaysSplit, ClusterSpec, GroupFeatures, Scheduler,
    min_shards)
from sibylkv import scheduler_fit as F  # noqa: E402

MODELS = {"qwen25_7b_1m": QWEN25_7B_1M, "llama31_8b": LLAMA_31_8B}
CLUSTERS = {"a5000x2": A5000_X2, "default": ClusterSpec()}
SIBLINGS = (4, 8, 16, 32)
PREFIXES = (64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024)
DEFAULT_OVERLAP = 0.7


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", nargs="+", required=True, help="bench_kernels.py CSV(s)")
    ap.add_argument("--sharded", nargs="*", default=None, help="bench_sharded.py CSV(s) (optional)")
    ap.add_argument("--collective", default="allgather", choices=["allgather", "reduce_scatter"])
    ap.add_argument("--model", default="qwen25_7b_1m", choices=sorted(MODELS))
    ap.add_argument("--cluster", default="a5000x2", choices=sorted(CLUSTERS))
    ap.add_argument("--select", default=None, help="keep only kernel rows with this select column (tokens/pages)")
    ap.add_argument("--graphs", default=None, help="keep only kernel rows with this graphs column (no/yes)")
    ap.add_argument("--kv-dtype", default=None, help="keep only kernel rows with this kv_dtype column (bf16/fp8)")
    ap.add_argument("--topk", type=float, default=None,
                    help="tokens each sibling fetches in the grid; default: median measured pages_per_sibling*page")
    ap.add_argument("--out", default=None, help="default results/scheduler/fit_<gpu>.json")
    return ap.parse_args(argv)


def _filter(rows, col, val):
    return rows if val is None else [r for r in rows if r.get(col, "") == val]


def _decide(policy, g, m, c):
    """(shards, precision, est ms/step) or None if it does not fit."""
    try:
        if isinstance(policy, AlwaysSplit):  # AlwaysSplit itself does not check memory
            d0 = min_shards(g, m, c, "bf16")
            if d0 is None or d0 > c.num_gpus:
                return None
        dec = policy.decide(g)
    except RuntimeError:
        return None
    return dec.shards, dec.precision, dec.est_step_s * 1e3


def main(argv=None):
    a = parse_args(argv)
    m, base = MODELS[a.model], CLUSTERS[a.cluster]
    rows = _filter(_filter(F.read_csvs(a.kernels), "select", a.select), "graphs", a.graphs)
    rows = _filter(rows, "kv_dtype", a.kv_dtype)          # bf16 and fp8 timings must not be fitted together
    sib = F.method_rows(rows)
    if not sib:
        raise SystemExit("no sibyl rows in the kernel CSV(s) after filtering")
    gpus = sorted({r["gpu"] for r in sib})
    if len(gpus) > 1:
        raise SystemExit(f"kernel CSVs mix GPUs {gpus}; fit one GPU at a time")
    for col in ("select", "graphs", "kv_dtype"):
        vals = sorted({r.get(col, "") for r in sib})
        if len(vals) > 1:
            print(f"warning: rows mix {col}={vals}; filter with --{col} for a cleaner fit", flush=True)
    gpu = gpus[0]

    att = F.fit_attention(rows, m)
    sel = F.fit_selection(rows, m, base)
    link = merge_ms = None
    if a.sharded:
        srows = F.read_csvs(a.sharded)
        link = F.fit_link(srows, m, a.collective)
        merge_ms = F.fit_merge_ms(srows) if a.collective == "allgather" else 0.0
    c = F.fitted_cluster(base, attention=att, selection=sel, link=link, merge_ms=merge_ms)

    print(f"GPU {gpu}  model {a.model}  cluster preset {a.cluster}  ({len(sib)} sibyl rows)")
    print(f"attention : attn_ms = {att.intercept:.4f} ms + bytes / {c.fetch_bw / 1e9:.1f} GB/s   "
          f"R^2 {att.r2:.3f}  rms resid {att.summary()['rms_residual']:.4f} ms")
    print(f"selection : select_ms - scan = {sel.intercept:.4f} ms + {sel.slope * 1e3:.2f} us * n   "
          f"R^2 {sel.r2:.3f}  rms resid {sel.summary()['rms_residual']:.4f} ms")
    if link is not None:
        print(f"link      : comm_ms = {link.intercept:.4f} ms + bytes*(W-1)/W / {c.link_bw / 1e9:.2f} GB/s   "
              f"R^2 {link.r2:.3f}  ({a.collective})")
        print(f"merge     : {merge_ms:.4f} ms per layer")
    else:
        print(f"link      : no sharding CSV; placeholders kept (latency {c.link_latency_s * 1e6:.0f} us, "
              f"{c.link_bw / 1e9:.0f} GB/s)")

    val = F.validate(rows, m, c)
    print(f"validation: {val['n_rows']} sibyl rows, per-layer total_ms via step_cost: "
          f"median rel err {100 * val['median_rel_err']:.1f}%, max {100 * val['max_rel_err']:.1f}%")

    measured = F.measured_overlap(rows)
    topk = a.topk or statistics.median(float(r["pages_per_sibling"]) * int(r["page"]) for r in sib)
    policies = {"sched_latency": Scheduler(m, c, "latency"), "sched_gpu_time": Scheduler(m, c, "gpu_time"),
                "always_one_gpu": AlwaysOneGPU(m, c), "always_split": AlwaysSplit(m, c)}
    print(f"grid: topk {topk:.0f} tokens/sibling, overlap {'measured per n' if measured else DEFAULT_OVERLAP}, "
          f"bf16 only; est ms per decode step (all {m.num_layers} layers, attention side)")
    hdr = f"{'n':>3} {'prefix':>7} {'overlap':>7} | " + " | ".join(f"{k:>16}" for k in policies)
    print(hdr)
    print("-" * len(hdr))
    grid = []
    for n in SIBLINGS:
        overlap = measured.get(n, DEFAULT_OVERLAP)
        for P in PREFIXES:
            g = GroupFeatures(n_siblings=n, prefix_len=P, topk=topk, overlap=overlap,
                              accuracy_drop={"bf16": 0.0})
            cells = []
            for name, pol in policies.items():
                d = _decide(pol, g, m, c)
                grid.append(dict(n=n, prefix_len=P, overlap=overlap, policy=name,
                                 fits=d is not None, shards=d and d[0], precision=d and d[1],
                                 est_ms_per_step=d and d[2]))
                cells.append("does not fit" if d is None else f"{d[0]}x{d[1]} {d[2]:7.2f}")
            print(f"{n:>3} {P // 1024:>6}K {overlap:7.3f} | " + " | ".join(f"{s:>16}" for s in cells))

    out = pathlib.Path(a.out or f"results/scheduler/fit_{gpu.replace(' ', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(
        gpu=gpu, model=a.model, cluster_preset=a.cluster,
        inputs=dict(kernels=a.kernels, sharded=a.sharded, select=a.select, graphs=a.graphs, kv_dtype=a.kv_dtype),
        fits=dict(attention=att.summary(), selection=sel.summary(),
                  link=link.summary() if link else None, merge_ms=merge_ms),
        cluster=F.dataclasses.asdict(c),
        validation=val,
        grid=dict(topk=topk, measured_overlap={str(k): v for k, v in measured.items()},
                  default_overlap=DEFAULT_OVERLAP, accuracy_drop={"bf16": 0.0}, rows=grid),
    )
    out.write_text(json.dumps(F.to_jsonable(result), indent=1))
    print(f"wrote {out}")
    return str(out)


if __name__ == "__main__":
    main()
