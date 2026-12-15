"""Aggregate finished sweep runs into summary tables, overlap curves and union-factor comparisons.

Pipeline: per run, take the median over layers at each decode step (as scripts/measure_overlap.py's
own plot does); summarise a run as the mean of that curve over steps; then group runs that differ
only by seed and report mean / sample std across seeds. matplotlib is imported only by the plot_* functions.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import statistics
from collections import defaultdict

from .checks import check_run
from .config import ExperimentConfig, doc_label
from .runner import SweepPaths, read_status, verify_output

BASE_METRICS = ("jaccard_tok", "jaccard_blk", "union_factor_blk", "implied_overlap_blk",
                "blocks_per_sibling", "prefix_mass_in_topk")
# Added to measure_overlap.py after overlap_main ran; older outputs lack them and read as NaN.
# *_mid: same picks with the first/last --edge-tokens of the prefix dropped (attention sink, recency window).
EDGE_METRICS = ("jaccard_blk_mid", "union_factor_blk_mid", "core_frac_blk", "edge_mass")
# Added after overlap_groups' first run: with 64-token blocks and 64 siblings the block union nears the
# whole prefix (a ceiling of prefix blocks / blocks per sibling), so large groups need the token-level union.
TOKEN_METRICS = ("union_factor_tok",)
METRICS = BASE_METRICS + EDGE_METRICS + TOKEN_METRICS
GROUP_AXES = ("doc", "workload", "siblings", "topk_ratio", "block_size", "prefix_tokens")
SWEEP_AXES = ("siblings", "topk_ratio", "block_size", "prefix_tokens")
# derived, see add_derived. union_kv_tokens: prefix tokens the union gather loads per step (blocks x B)
EXTRA = ("union_factor_pred", "gather_savings", "union_kv_tokens")
PERF = ("peak_alloc_gib", "peak_reserved_gib", "kv_copy_factor", "prefill_s", "decode_ms_per_step", "run_s")


def read_overlap_csv(path) -> list:
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def step_curves(rows) -> dict:
    """{metric: (steps, median over layers per step)}; NaN for metrics the output does not have."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for m in METRICS:
            by[m][int(r["step"])].append(r.get(m, math.nan))
    steps = sorted(by[METRICS[0]])
    return {m: (steps, [statistics.median(by[m][s]) for s in steps]) for m in METRICS}


def predicted_union_factor(n: int, jaccard: float) -> float:
    """Union factor implied by PAIRWISE overlap alone, assuming equal-size sets and one shared core:
    pairwise containment o = 2J/(1+J), uf = 1 + (n-1)(1-o). Observed < prediction means overlap is
    more than pairwise (a common core); observed > prediction means picks are more scattered."""
    o = 2 * jaccard / (1 + jaccard) if jaccard > -1 else 0.0
    return 1 + (n - 1) * (1 - o)


def add_derived(curves: dict, n: int, block_size: int = 1) -> dict:
    steps, jac = curves["jaccard_blk"]
    _, uf = curves["union_factor_blk"]
    _, bps = curves["blocks_per_sibling"]
    curves = dict(curves)
    curves["union_factor_pred"] = (steps, [predicted_union_factor(n, j) for j in jac])
    curves["gather_savings"] = (steps, [n / u if u > 0 else float("nan") for u in uf])
    curves["union_kv_tokens"] = (steps, [u * b * block_size for u, b in zip(uf, bps)])
    return curves


def load_runs(root, name):
    """-> (records, skipped) for every `done` run whose output verifies. record: config, curves, summary."""
    paths = SweepPaths(root, name)
    try:
        listing = json.loads(paths.spec.read_text())["runs"]
    except (OSError, ValueError, KeyError):
        raise FileNotFoundError(f"no sweep manifest at {paths.spec}; run scripts/run_sweep.py first")
    records, skipped = [], []
    for item in listing:
        cfg = ExperimentConfig.from_dict(item["config"])
        st = read_status(paths, cfg.run_id)
        ok, why = verify_output(cfg, paths.csv(cfg.run_id))
        if not ok or (st and st.get("state") not in ("done",)):
            skipped.append((cfg.run_id, (st or {}).get("state", "never run") if ok else why))
            continue
        rows = read_overlap_csv(paths.csv(cfg.run_id))
        try:
            samples = json.loads(paths.samples(cfg.run_id).read_text())
        except (OSError, ValueError):
            samples = None
        curves = add_derived(step_curves(rows), cfg.siblings, cfg.block_size)
        summary = {m: statistics.fmean(c[1]) for m, c in curves.items()}
        records.append(dict(config=cfg, curves=curves, summary=summary,
                            perf=(samples or {}).get("perf") or {}, checks=check_run(cfg, rows, samples)))
    return records, skipped


def _std(xs):
    if any(math.isnan(x) for x in xs):  # statistics.stdev raises on NaN
        return math.nan
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _mean_std(xs):
    return statistics.fmean(xs), _std(xs)


def group_key(cfg):
    return tuple(doc_label(cfg.doc) if a == "doc" else getattr(cfg, a) for a in GROUP_AXES)


def aggregate(records) -> list:
    """Group seeds together. Each group: key fields, n_seeds, seeds, {metric: (mean, std)}, mean step curves."""
    groups = defaultdict(list)
    for r in records:
        groups[group_key(r["config"])].append(r)
    out = []
    for key in sorted(groups):
        rs = groups[key]
        g = dict(zip(GROUP_AXES, key))
        g["n_seeds"] = len(rs)
        g["seeds"] = sorted(r["config"].seed for r in rs)
        g["metrics"] = {m: _mean_std([r["summary"][m] for r in rs]) for m in METRICS + EXTRA}
        curves = {}
        for m in METRICS + EXTRA:
            L = min(len(r["curves"][m][0]) for r in rs)  # all equal for a fixed `steps`; be safe
            steps = rs[0]["curves"][m][0][:L]
            vals = [[r["curves"][m][1][i] for r in rs] for i in range(L)]
            curves[m] = (steps, [statistics.fmean(v) for v in vals], [_std(v) for v in vals])
        g["curves"] = curves
        out.append(g)
    return out


def write_runs_csv(records, path):
    cols = ["run_id", "seed", *GROUP_AXES, *METRICS, *EXTRA, *PERF]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(records, key=lambda r: r["config"].run_id):
            c = r["config"]
            w.writerow([c.run_id, c.seed, *group_key(c),
                        *(f"{r['summary'][m]:.6g}" for m in METRICS + EXTRA),
                        *(r.get("perf", {}).get(p, "") for p in PERF)])


def write_summary_csv(groups, path):
    cols = [*GROUP_AXES, "n_seeds"] + [f"{m}_{s}" for m in METRICS + EXTRA for s in ("mean", "std")]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for g in groups:
            w.writerow([*(g[a] for a in GROUP_AXES), g["n_seeds"],
                        *(f"{v:.6g}" for m in METRICS + EXTRA for v in g["metrics"][m])])


def resource_report(records) -> list:
    """Human-readable lines: worst-case memory and timing across runs that recorded `perf`."""
    rs = [r for r in records if r.get("perf", {}).get("peak_reserved_gib") is not None]
    if not rs:
        return []
    worst = max(rs, key=lambda r: r["perf"]["peak_reserved_gib"])
    p = worst["perf"]
    lines = [f"peak GPU memory: {p['peak_reserved_gib']} GiB reserved / {p.get('peak_alloc_gib')} GiB allocated "
             f"of {p.get('total_gib', '?')} GiB on {p.get('gpu', '?')}  ({worst['config'].run_id})",
             f"  of which prefix KV {p.get('kv_prefix_gib')} GiB x{p.get('kv_copy_factor')} siblings "
             f"= {p.get('kv_after_repeat_gib')} GiB"]
    total = sum(r["perf"].get("run_s", 0) for r in rs)
    lines.append(f"run time: {total:.0f} s total over {len(rs)} runs; "
                 f"max {max(r['perf'].get('run_s', 0) for r in rs):.0f} s; "
                 f"prefill max {max(r['perf'].get('prefill_s', 0) for r in rs):.1f} s; "
                 f"decode max {max(r['perf'].get('decode_ms_per_step', 0) for r in rs):.0f} ms/step")
    return lines


def default_reference(groups, given=None) -> dict:
    """Value of each sweep axis to hold fixed while another varies: `given`, else the lower median of
    the values present."""
    ref = {}
    for a in SWEEP_AXES:
        vals = sorted({g[a] for g in groups})
        ref[a] = (given or {}).get(a, vals[(len(vals) - 1) // 2])
    docs = sorted({g["doc"] for g in groups})
    if len(docs) > 1:  # per-axis plots show one document; plot_by_doc compares them
        given_doc = (given or {}).get("doc", "")
        ref["doc"] = doc_label(given_doc) if given_doc != "" else ("asyncio" if "asyncio" in docs else docs[0])
    return ref


def at_reference(groups, ref, vary=None):
    """Groups matching `ref` on every axis except `vary`."""
    return [g for g in groups if all(g[a] == v for a, v in ref.items() if a != vary)]


def by_workload(gs):
    d = defaultdict(list)
    for g in gs:
        d[g["workload"]].append(g)
    return dict(sorted(d.items()))


# ---- plots (matplotlib, lazy) ------------------------------------------------------------------

WORKLOAD_STYLE = {"best_of_n": ("#0072B2", "o", "best-of-n"), "many_questions": ("#D55E00", "s", "many-questions")}
LABELS = {"siblings": "sibling count n", "topk_ratio": "top-k ratio (k / prefix)",
          "block_size": "block size (tokens)", "prefix_tokens": "prefix length (tokens)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "lines.linewidth": 1.8, "axes.titlesize": 10})
    return plt


def _style(w):
    return WORKLOAD_STYLE.get(w, ("#555555", "^", w))


def _log_x(ax, xs, base):
    from matplotlib.ticker import NullLocator
    ax.set_xscale("log", base=base)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.xaxis.set_minor_locator(NullLocator())


def _ref_text(ref, vary=None):
    return ", ".join(f"{a}={v:g}" if isinstance(v, float) else f"{a}={v}" for a, v in ref.items() if a != vary)


def plot_overlap_curves(groups, ref, path):
    """Overlap vs decode step at the reference point, one line per workload (band = std across seeds)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, m, title in zip(axes, ("implied_overlap_blk", "jaccard_blk", "union_factor_blk"),
                            ("Implied overlap o (blocks)", "Pairwise Jaccard (blocks)", "Union factor (blocks)")):
        for w, gs in by_workload(at_reference(groups, ref)).items():
            for g in gs:
                steps, mean, std = g["curves"][m]
                color, _, label = _style(w)
                ax.plot(steps, mean, color=color, label=f"{label} (n={g['siblings']}, {g['n_seeds']} seed(s))")
                ax.fill_between(steps, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)],
                                color=color, alpha=0.15, linewidth=0)
        ax.set_title(title)
        ax.set_xlabel("decode step")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Overlap over decoding  [{_ref_text(ref)}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_param_sweeps(groups, ref, path):
    """Mean overlap vs each swept axis (others at the reference point), one line per workload."""
    axes_to_plot = [a for a in SWEEP_AXES if len({g[a] for g in groups}) > 1]
    if not axes_to_plot:
        return False
    plt = _plt()
    fig, axes = plt.subplots(1, len(axes_to_plot), figsize=(max(4.6 * len(axes_to_plot), 6), 4.2), squeeze=False)
    for ax, a in zip(axes[0], axes_to_plot):
        for w, gs in by_workload(at_reference(groups, ref, vary=a)).items():
            gs = sorted(gs, key=lambda g: g[a])
            color, marker, label = _style(w)
            x = [g[a] for g in gs]
            mean = [g["metrics"]["implied_overlap_blk"][0] for g in gs]
            std = [g["metrics"]["implied_overlap_blk"][1] for g in gs]
            ax.errorbar(x, mean, yerr=std, color=color, marker=marker, capsize=3, label=label)
        ax.set_xlabel(LABELS[a])
        ax.set_ylabel("implied overlap o (blocks, mean over steps)")
        _log_x(ax, sorted({g[a] for g in groups}), 2)
        ax.set_title(f"fixed: {_ref_text(ref, a)}", fontsize=8)
        ax.legend(fontsize=8)
    fig.suptitle("Implied block overlap vs each swept axis (mean ± std across seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def plot_union_factor(groups, ref, path):
    """Observed union factor vs sibling count per workload, against 1 (full overlap), n (none) and the
    pairwise-overlap prediction."""
    ns = sorted({g["siblings"] for g in groups})
    if len(ns) < 2:
        return False
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    for w, gs in by_workload(at_reference(groups, ref, vary="siblings")).items():
        gs = sorted(gs, key=lambda g: g["siblings"])
        color, marker, label = _style(w)
        x = [g["siblings"] for g in gs]
        ax.errorbar(x, [g["metrics"]["union_factor_blk"][0] for g in gs],
                    yerr=[g["metrics"]["union_factor_blk"][1] for g in gs],
                    color=color, marker=marker, capsize=3, label=f"{label} observed")
        ax.plot(x, [g["metrics"]["union_factor_pred"][0] for g in gs], color=color, linestyle="--",
                label=f"{label} pairwise-predicted")
        ax2.errorbar(x, [g["metrics"]["gather_savings"][0] for g in gs],
                     yerr=[g["metrics"]["gather_savings"][1] for g in gs], color=color, marker=marker,
                     capsize=3, label=label)
    ax.plot(ns, ns, color="#888888", linestyle=":", label="no overlap (uf = n)")
    ax.plot(ns, [1] * len(ns), color="#888888", linestyle="-.", label="full overlap (uf = 1)")
    ax.set_xlabel(LABELS["siblings"])
    ax.set_ylabel("union factor (blocks)")
    ax.set_title("Union factor: observed vs bounds")
    ax.legend(fontsize=7)
    ax2.set_xlabel(LABELS["siblings"])
    ax2.set_ylabel("n / union factor")
    ax2.set_title("KV blocks loaded: per-request ÷ union gather")
    ax2.legend(fontsize=8)
    for a in (ax, ax2):
        _log_x(a, ns, 2)
    fig.suptitle(f"[others fixed: {_ref_text(ref, 'siblings')}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def write_bytes_csv(groups, path):
    """Bytes per decode step and layer for every mode, per group, for each model in kvbytes.SPECS."""
    from .kvbytes import MODES as BYTE_MODES, SPECS, group_bytes
    cols = [*GROUP_AXES, "model", "mode", "kv_tokens", "kv_bytes", "index_bytes", "total_bytes",
            "vs_hydragen", "vs_per_request_sparse", "time_us_bw_bound"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for g in groups:
            for spec in SPECS.values():
                b = group_bytes(g, spec)
                for mode in BYTE_MODES:
                    m = b[mode]
                    w.writerow([*(g[a] for a in GROUP_AXES), spec.name, mode, f"{m['kv_tokens']:.0f}",
                                f"{m['kv_bytes']:.0f}", f"{m['index_bytes']:.0f}", f"{m['total_bytes']:.0f}",
                                f"{m['total_bytes'] / b['hydragen']['total_bytes']:.4g}",
                                f"{m['total_bytes'] / b['per_request_sparse']['total_bytes']:.4g}",
                                f"{m['time_us']:.4g}"])


MODE_STYLE = {"sibyl": ("#0072B2", "o", "SibylKV (batched indexer + union gather)"),
              "per_request_sparse": ("#D55E00", "s", "per-request sparse"),
              "hydragen": ("#555555", None, "Hydragen (dense, prefix loaded once)"),
              "per_request_dense": ("#CC79A7", "^", "per-request dense")}


def plot_kv_bytes(groups, ref, path, spec_key="llama-3.1-8b"):
    """Bytes per decode step relative to Hydragen, vs sibling count and vs block size."""
    from .kvbytes import SPECS, group_bytes
    spec = SPECS[spec_key]
    panels = [a for a in ("siblings", "block_size") if len({g[a] for g in at_reference(groups, ref, vary=a)}) > 1]
    if not panels:
        return False
    plt = _plt()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4), squeeze=False)
    for ax, a in zip(axes[0], panels):
        xs = sorted({g[a] for g in at_reference(groups, ref, vary=a)})
        for w, gs in by_workload(at_reference(groups, ref, vary=a)).items():
            gs = sorted(gs, key=lambda g: g[a])
            rel = [group_bytes(g, spec) for g in gs]
            for mode in ("sibyl", "per_request_sparse", "per_request_dense"):
                color, marker, label = MODE_STYLE[mode]
                ax.plot([g[a] for g in gs], [r[mode]["total_bytes"] / r["hydragen"]["total_bytes"] for r in rel],
                        color=color, marker=marker, linestyle=WORKLOAD_LINES.get(w, ":"),
                        label=f"{label}, {_style(w)[2]}")
        color, _, label = MODE_STYLE["hydragen"]
        ax.axhline(1.0, color=color, linestyle="-.", linewidth=1.2, label=label)
        from matplotlib.ticker import FuncFormatter, NullLocator
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(LABELS[a])
        ax.set_ylabel("bytes per decode step ÷ Hydragen's")
        _log_x(ax, xs, 2)
        ax.set_title(f"fixed: {_ref_text(ref, a)}", fontsize=8)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"KV + indexer bytes per decode step and layer (sizes: {spec.name}; overlap as measured; "
                 f"below 1 = less than dense shared-prefix attention)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


DOC_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")  # Okabe-Ito order
DOC_MARKERS = ("o", "s", "^", "D", "v", "P")
WORKLOAD_LINES = {"best_of_n": "-", "many_questions": "--"}


def plot_by_doc(groups, ref, path):
    """Per document, vs sibling count: union factor with all picks, with the edge tokens (sink + recency)
    dropped, and the share of blocks every sibling picked. Colour/marker = document, line = workload."""
    docs = sorted({g["doc"] for g in groups})
    if len(docs) < 2:
        return False
    ref = {a: v for a, v in ref.items() if a != "doc"}
    gs_ref = at_reference(groups, ref, vary="siblings")
    plt = _plt()
    panels = (("union_factor_blk", "Union factor (blocks), all picks"),
              ("union_factor_blk_mid", "Union factor, sink + recency tokens dropped"),
              ("core_frac_blk", "Blocks every sibling picked / blocks any picked"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ns = sorted({g["siblings"] for g in gs_ref})
    for ax, (m, title) in zip(axes, panels):
        for i, doc in enumerate(docs):
            for w, gs in by_workload([g for g in gs_ref if g["doc"] == doc]).items():
                gs = sorted(gs, key=lambda g: g["siblings"])
                ax.errorbar([g["siblings"] for g in gs], [g["metrics"][m][0] for g in gs],
                            yerr=[g["metrics"][m][1] for g in gs], color=DOC_COLORS[i % len(DOC_COLORS)],
                            marker=DOC_MARKERS[i % len(DOC_MARKERS)], linestyle=WORKLOAD_LINES.get(w, ":"),
                            capsize=3, label=f"{doc}, {_style(w)[2]}")
        ax.set_title(title)
        ax.set_xlabel(LABELS["siblings"])
        if len(ns) > 1:
            _log_x(ax, ns, 2)
    axes[0].set_ylabel("union factor (1 = full overlap, n = none)")
    axes[2].set_ylabel("core fraction")
    axes[0].legend(fontsize=7, loc="upper left")  # union factor rises with n, so the top left is empty
    fig.suptitle(f"Overlap by document (mean ± std across seeds)  [{_ref_text(ref, 'siblings')}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def analyze(root, name, outdir=None, reference=None, plots=True, log=print) -> dict:
    """Load a sweep, write runs.csv / summary.csv (+ PNGs). Returns what was produced."""
    records, skipped = load_runs(root, name)
    outdir = pathlib.Path(outdir or SweepPaths(root, name).dir / "analysis")
    outdir.mkdir(parents=True, exist_ok=True)
    groups = aggregate(records)
    produced = []
    if skipped:
        log(f"{len(skipped)} run(s) not included: " + ", ".join(f"{r} ({why})" for r, why in skipped[:5])
            + (" ..." if len(skipped) > 5 else ""))
    if not records:
        log("no completed runs")
        return dict(records=0, skipped=skipped, files=produced)
    problems = [(r["config"].run_id, lvl, msg) for r in records for lvl, msg in r["checks"]]
    with open(outdir / "checks.txt", "w") as f:
        for rid, lvl, msg in problems:
            f.write(f"{lvl.upper()}  {rid}: {msg}\n")
    n_err = sum(1 for _, lvl, _ in problems if lvl == "error")
    log(f"checks: {len(records)} runs, {n_err} error(s), {len(problems) - n_err} warning(s)"
        + (f" -> {outdir / 'checks.txt'}" if problems else ""))
    for rid, lvl, msg in problems[:10]:
        log(f"  {lvl.upper()} {rid}: {msg}")
    for line in resource_report(records):
        log(line)
    write_runs_csv(records, outdir / "runs.csv")
    write_summary_csv(groups, outdir / "summary.csv")
    write_bytes_csv(groups, outdir / "kv_bytes.csv")
    produced += ["runs.csv", "summary.csv", "kv_bytes.csv", "checks.txt"]
    if plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            log("matplotlib not installed; wrote tables only")
        else:
            try:
                spec_ref = json.loads(SweepPaths(root, name).spec.read_text())["spec"].get("reference")
            except (OSError, ValueError, KeyError):
                spec_ref = None
            ref = default_reference(groups, {**(spec_ref or {}), **(reference or {})})
            plot_overlap_curves(groups, ref, outdir / "overlap_curves.png")
            produced.append("overlap_curves.png")
            for fn, f in ((plot_param_sweeps, "overlap_vs_params.png"), (plot_union_factor, "union_factor.png"),
                          (plot_by_doc, "overlap_by_doc.png"), (plot_kv_bytes, "kv_bytes.png")):
                if fn(groups, ref, outdir / f):
                    produced.append(f)
    return dict(records=len(records), skipped=skipped, files=produced, outdir=str(outdir),
                errors=n_err, problems=problems)
