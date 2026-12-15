"""Summarise scripts/bench_decode.py --replay output (decode-step latency on real selections). Torch-free.

Per (workload, doc, siblings, mode, block size): median attention time over the replayed
(step, layer) selections, median attention + indexer time, mean KV tokens loaded, and the largest
output difference between union gather and per-request sparse (should be ~0: same math, different
summation order). Also cross-checks the replay's union factor, recomputed from the raw saved token
ids, against the union_factor_blk measure_overlap.py wrote for the same step and layer.

When present, also summarises bench/shards.csv (union gather split over d token-range shards: critical
path, load imbalance, merged output vs unsharded) and bench/indexer.csv (batched vs per-request indexer
scans).
"""
from __future__ import annotations

import csv
import pathlib
import statistics
from collections import defaultdict

from .config import doc_label
from .kvbytes import SPECS
from .runner import SweepPaths

KEY = ("workload", "doc", "siblings", "mode", "block_size")
EXACT_TOL = 1e-3     # fp32 accumulation, different summation order
UF_TOL = 1e-3        # the overlap CSV rounds to 4 decimals


def read_replay(path) -> list:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["doc"] = doc_label(r["doc"] or None)
        for c in ("siblings", "prefix_tokens", "topk", "step", "layer", "block_size", "union_tokens"):
            r[c] = int(float(r[c]))
        for c in ("attn_ms", "indexer_ms", "tokens_loaded", "uf_blk_orig"):
            r[c] = float(r[c])
        r["max_abs_diff"] = float(r["max_abs_diff"]) if r["max_abs_diff"] not in ("", None) else None
    return rows


def summarize(rows, spec_key="llama-3.1-8b") -> list:
    spec = SPECS[spec_key]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in KEY)].append(r)
    out = []
    for key in sorted(groups):
        rs = groups[key]
        g = dict(zip(KEY, key))
        tokens = statistics.fmean(r["tokens_loaded"] for r in rs)
        idx_bytes = {"sibyl": 1, "per_request_sparse": g["siblings"]}.get(g["mode"], 0) * rs[0]["prefix_tokens"] \
            * spec.index_bytes
        diffs = [r["max_abs_diff"] for r in rs if r["max_abs_diff"] is not None]
        g.update(samples=len(rs), attn_ms=statistics.median(r["attn_ms"] for r in rs),
                 indexer_ms=statistics.median(r["indexer_ms"] for r in rs),
                 total_ms=statistics.median(r["attn_ms"] + r["indexer_ms"] for r in rs),
                 tokens_loaded=tokens, prefix_tokens=rs[0]["prefix_tokens"],
                 bw_bound_us=spec.time_us(tokens * spec.kv_bytes + idx_bytes),
                 max_abs_diff=max(diffs) if diffs else None)
        out.append(g)
    return out


def crosscheck(rows, root, name) -> tuple:
    """(max |replay uf - measured uf|, rows compared). Replay recomputes the union factor from the
    saved token ids; the overlap CSV computed it inside measure_overlap.py during decoding."""
    paths = SweepPaths(root, name)
    worst, n = 0.0, 0
    seen = {}
    for r in rows:
        if r["mode"] != "sibyl":
            continue
        if r["run"] not in seen:
            try:
                with open(paths.csv(r["run"]), newline="") as f:
                    seen[r["run"]] = {(int(x["step"]), int(x["layer"])): float(x["union_factor_blk"])
                                      for x in csv.DictReader(f)}
            except OSError:
                seen[r["run"]] = {}
        ref = seen[r["run"]].get((r["step"], r["layer"]))
        if ref is not None:
            worst = max(worst, abs(ref - r["uf_blk_orig"]))
            n += 1
    return worst, n


def write_summary(summary, path):
    cols = [*KEY, "samples", "attn_ms", "indexer_ms", "total_ms", "tokens_loaded", "prefix_tokens", "bw_bound_us",
            "max_abs_diff"]
    _write_table(summary, cols, path)


def _write_table(rows, cols, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for g in rows:
            w.writerow([g[c] if not isinstance(g[c], float) else f"{g[c]:.5g}" for c in cols])


def _read_csv(path, ints=(), floats=()) -> list:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in ints:
            r[c] = int(float(r[c]))
        for c in floats:
            r[c] = float(r[c]) if r[c] not in ("", None) else float("nan")
    return rows


# ---------------------------------------------------------------- sharded replay (bench/shards.csv)
SHARD_KEY = ("siblings", "block_size", "shards")


def summarize_shards(rows) -> list:
    """Per (siblings, block size, shard count d), over the replayed (run, step, layer) selections: median
    unsharded union-gather time, median critical path on d GPUs (slowest shard + merge), the speedup
    between them, median load imbalance (most tokens on one shard / mean per shard), and two exactness
    checks: merged vs unsharded output, and shard tokens adding up to the unsharded union."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in SHARD_KEY)].append(r)
    out = []
    for key in sorted(groups):
        rs = groups[key]
        g = dict(zip(SHARD_KEY, key))
        crit = statistics.median(r["shard_max_ms"] + r["merge_ms"] for r in rs)
        one = statistics.median(r["unsharded_ms"] for r in rs)
        g.update(samples=len(rs), unsharded_ms=one, critical_ms=crit, speedup=one / crit if crit else float("nan"),
                 merge_ms=statistics.median(r["merge_ms"] for r in rs),
                 imbalance=statistics.median(r["tokens_max"] / r["tokens_mean"] for r in rs if r["tokens_mean"] > 0),
                 tokens_per_shard=statistics.fmean(r["tokens_mean"] for r in rs),
                 tokens_unsharded=statistics.fmean(r["tokens_unsharded"] for r in rs),
                 token_mismatch=max(abs(r["tokens_total"] - r["tokens_unsharded"]) for r in rs),
                 merge_bytes=rs[0]["merge_bytes"], max_abs_diff=max(r["max_abs_diff"] for r in rs))
        out.append(g)
    return out


def plot_shards(summary, path):
    """Critical path and load imbalance vs shard count, one line per (block size, sibling count)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {1: "#009E73", 64: "#0072B2", 16: "#56B4E9", 32: "#E69F00", 128: "#CC79A7"}
    styles = {4: ":", 8: "--", 16: "-"}
    for (n, B) in sorted({(g["siblings"], g["block_size"]) for g in summary}):
        gs = sorted((g for g in summary if g["siblings"] == n and g["block_size"] == B), key=lambda g: g["shards"])
        ds = [1] + [g["shards"] for g in gs]
        label = f"{'token-level' if B == 1 else f'{B}-token blocks'}, n={n}"
        kw = dict(color=colors.get(B, "#555555"), linestyle=styles.get(n, "-"), marker="o", markersize=4)
        axes[0].plot(ds, [gs[0]["unsharded_ms"]] + [g["critical_ms"] for g in gs], label=label, **kw)
        axes[1].plot(ds, [1.0] + [g["imbalance"] for g in gs], label=label, **kw)
    for ax, ylabel, title in ((axes[0], "ms per decode step, one layer", "Slowest shard + merge (d = 1: unsharded)"),
                              (axes[1], "most tokens on one shard ÷ mean", "Load imbalance across shards")):
        ax.set_xscale("log", base=2)
        ds = sorted({1} | {g["shards"] for g in summary})
        ax.set_xticks(ds)
        ax.set_xticklabels([str(d) for d in ds])
        ax.set_xlabel("shards d (token ranges of the prefix)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle("Sharded union gather on real selections (shards timed one after another on one GPU; "
                 "Llama-3.1-8B attention shapes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- indexer microbenchmark (bench/indexer.csv)
INDEXER_SERIES = (("batched_ms", "#0072B2", "-", "batched: one scan for all siblings"),
                  ("copies_ms", "#D55E00", "--", "per-request: n key copies, one kernel"),
                  ("loop_ms", "#CC79A7", ":", "per-request: n separate scans"))


def summarize_indexer(rows) -> list:
    out = []
    for r in sorted(rows, key=lambda r: (r["prefix_tokens"], r["siblings"])):
        g = dict(r)
        g["speedup_vs_copies"] = r["copies_ms"] / r["batched_ms"] if r["batched_ms"] > 0 else float("nan")
        g["speedup_vs_loop"] = r["loop_ms"] / r["batched_ms"] if r["batched_ms"] > 0 else float("nan")
        g["key_bytes_per_request"] = r["key_bytes"] * r["siblings"]
        out.append(g)
    return out


def plot_indexer(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ls = sorted({g["prefix_tokens"] for g in summary})
    fig, axes = plt.subplots(1, len(Ls), figsize=(5 * len(Ls), 4.2), squeeze=False)
    for ax, L in zip(axes[0], Ls):
        gs = sorted((g for g in summary if g["prefix_tokens"] == L), key=lambda g: g["siblings"])
        ns = [g["siblings"] for g in gs]
        for field, color, style, label in INDEXER_SERIES:
            ax.plot(ns, [g[field] for g in gs], color=color, linestyle=style, marker="o", markersize=4, label=label)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(x) for x in ns])
        ax.set_xlabel("sibling count n")
        ax.set_ylabel("ms per decode step, one layer")
        ax.set_title(f"prefix {L // 1024}K tokens", fontsize=10)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"Indexer scan of the shared prefix ({summary[0]['index_heads']} heads × {summary[0]['index_dim']} "
                 f"dims, bf16 keys; top-k not included)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


SERIES = (("hydragen", 0, "#555555", "-.", "Hydragen (dense, prefix once)"),
          ("per_request_sparse", 1, "#D55E00", "-", "per-request sparse (own tokens only)"),
          ("sibyl", 64, "#0072B2", "-", "SibylKV, 64-token blocks"),
          ("sibyl", 16, "#56B4E9", "-", "SibylKV, 16-token blocks"),
          ("sibyl", 1, "#009E73", "-", "SibylKV, token-level union"),
          ("per_request_dense", 0, "#CC79A7", ":", "per-request dense"))


def plot(summary, path, doc=None):
    """Latency and KV tokens loaded vs sibling count, one document, best-of-n solid / many-questions dashed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    docs = sorted({g["doc"] for g in summary})
    doc = doc or ("asyncio" if "asyncio" in docs else docs[0])
    sub = [g for g in summary if g["doc"] == doc]
    ns = sorted({g["siblings"] for g in sub})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, field, ylabel, title in (
            (axes[0], "total_ms", "ms per decode step, one layer", "Measured: reference PyTorch kernels"),
            (axes[1], "bw_bound_us", "µs per decode step, one layer", "Bandwidth-bound estimate (fused kernel)"),
            (axes[2], "tokens_loaded", "KV tokens loaded per step", "KV tokens loaded (measured selections)")):
        for mode, B, color, style, label in SERIES:
            dense = mode in ("hydragen", "per_request_dense")  # selection-independent: draw once
            for w, dash in (("best_of_n", style), ("many_questions", "--")):
                if dense and w != "best_of_n":
                    continue
                gs = sorted((g for g in sub if g["mode"] == mode and g["block_size"] == B and g["workload"] == w),
                            key=lambda g: g["siblings"])
                if gs:
                    ax.plot([g["siblings"] for g in gs], [g[field] for g in gs], color=color, linestyle=dash,
                            marker="o", markersize=4, label=label if w == "best_of_n" else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))
        ax.set_xticks(ns)
        ax.set_xticklabels([str(x) for x in ns])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("sibling count n")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Decode step on real selections  [document: {doc}; Llama-3.1-8B attention shapes; "
                 f"solid = best-of-n, dashed = many-questions]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def analyze(root, name, log=print) -> dict:
    d = SweepPaths(root, name).dir / "bench"
    rows = read_replay(d / "replay.csv")
    summary = summarize(rows)
    write_summary(summary, d / "bench_summary.csv")
    files = ["bench_summary.csv"]
    worst_uf, compared = crosscheck(rows, root, name)
    diffs = [g["max_abs_diff"] for g in summary if g["max_abs_diff"] is not None]
    worst_diff = max(diffs) if diffs else 0.0
    errors = int(worst_uf > UF_TOL) + int(worst_diff > EXACT_TOL)
    log(f"union factor from saved selections vs measured during decoding: max diff {worst_uf:.2g} "
        f"over {compared} (step, layer) pairs" + ("  ERROR" if worst_uf > UF_TOL else "  ok"))
    log(f"union gather vs per-request sparse outputs: max abs diff {worst_diff:.2g}"
        + ("  ERROR" if worst_diff > EXACT_TOL else "  ok (same result)"))
    plots = [(plot, summary, f"bench_{doc}.png", doc) for doc in sorted({g["doc"] for g in summary})]

    shards = None
    if (d / "shards.csv").exists():
        shards = summarize_shards(_read_csv(
            d / "shards.csv", ints=("siblings", "block_size", "shards", "tokens_unsharded", "tokens_max",
                                    "tokens_total", "merge_bytes"),
            floats=("unsharded_ms", "shard_max_ms", "shard_mean_ms", "merge_ms", "tokens_mean", "max_abs_diff")))
        _write_table(shards, [*SHARD_KEY, "samples", "unsharded_ms", "critical_ms", "speedup", "merge_ms",
                              "imbalance", "tokens_per_shard", "tokens_unsharded", "token_mismatch", "merge_bytes",
                              "max_abs_diff"], d / "shards_summary.csv")
        files.append("shards_summary.csv")
        sh_diff = max(g["max_abs_diff"] for g in shards)
        sh_tok = max(g["token_mismatch"] for g in shards)
        errors += int(sh_diff > EXACT_TOL) + int(sh_tok > 0)
        log(f"sharded (merged) vs unsharded union gather: max abs diff {sh_diff:.2g}"
            + ("  ERROR" if sh_diff > EXACT_TOL else "  ok (same result)")
            + f"; shard tokens vs unsharded union: max mismatch {sh_tok}" + ("  ERROR" if sh_tok else "  ok"))
        plots.append((plot_shards, shards, "shards.png", None))

    indexer = None
    if (d / "indexer.csv").exists():
        indexer = summarize_indexer([r for r in _read_csv(
            d / "indexer.csv", ints=("prefix_tokens", "siblings", "index_heads", "index_dim", "key_bytes"),
            floats=("batched_ms", "loop_ms", "copies_ms", "topk_ms")) if r["batched_ms"] == r["batched_ms"]])
        _write_table(indexer, ["prefix_tokens", "siblings", "batched_ms", "copies_ms", "loop_ms", "topk_ms",
                               "speedup_vs_copies", "speedup_vs_loop", "key_bytes", "key_bytes_per_request"],
                     d / "indexer_summary.csv")
        files.append("indexer_summary.csv")
        plots.append((plot_indexer, indexer, "indexer.png", None))

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        log("matplotlib not installed; wrote tables only")
    else:
        for fn, data, fname, *extra in plots:
            fn(data, d / fname, *[x for x in extra if x is not None])
            files.append(fname)
    return dict(dir=str(d), files=files, errors=errors, uf_diff=worst_uf, compared=compared, out_diff=worst_diff,
                shards=shards, indexer=indexer)
