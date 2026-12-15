"""Single-GPU decode-step microbenchmark (one layer), synthetic tensors.

Compares the attention-side cost of one decode step for a sibling group:
  sibyl               batched indexer (1 scan) + union gather
  per_request_sparse  n indexer scans + n separate gathers
  hydragen            dense, siblings batched against the shared prefix
  per_request_dense   dense, one sibling at a time

Indexer scores are synthetic with a controllable sibling overlap: a shared
"hot set" of tokens plus per-sibling noise. Note the kernels are reference
PyTorch (einsum + gather), so absolute times are not representative of fused
kernels - use this for relative trends and bytes/blocks accounting.

  python scripts/bench_decode.py --prefix-lens 16384 65536 --siblings 8 --overlaps 0.3 0.7 0.9

Replay mode uses REAL selections instead: the top-k token ids measure_overlap.py saved with
--save-selections (sweep config `save_selections: true`), one row per (run, step, layer, mode, block size).
K/V values are still synthetic (only the selection pattern matters for what is loaded). Block size 1
is token-level union gather. Run it alone on the GPU; concurrent jobs distort the timings.

  python scripts/bench_decode.py --replay results/sweeps/bench_selections
  python scripts/analyze_bench.py bench_selections

--shards 2 4 8 (with --replay) also splits the prefix into d token-range shards, as if over d GPUs, and
times union gather on each shard for every saved selection (bench/shards.csv). The shards run one after
another on this GPU, so on d real GPUs the step would take about the slowest shard plus the merge. Each
merged result is checked against the unsharded one.

--indexer times the indexer alone (bench/indexer.csv, or results/bench/indexer.csv without --replay):
one batched scan of the shared prefix keys for n siblings vs n scans, over prefix lengths and sibling
counts. It does not depend on the selections.

  python scripts/bench_decode.py --replay results/sweeps/bench_selections --shards 2 4 8 --indexer
"""
import argparse
import csv
import glob
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv import (MODES, decode_step, indexer_scores, merge_many, select_topk, selection_mask,  # noqa: E402
                     shard_partials, union_gather_sparse)
from sibylkv.sparse import block_sets  # noqa: E402


def synthetic_group(n, L, hq, hkv, d, hi, di, s, device, dtype, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=g).to(device, dtype)
    return dict(q=r(n, hq, d), k=r(hkv, L, d), v=r(hkv, L, d), ks=r(n, hkv, s, d), vs=r(n, hkv, s, d),
                qi=r(n, hi, di), w=r(n, hi).abs(), ki=r(L, di))


def overlap_scores(n, L, topk, overlap, block, device, seed=0):
    """Scores whose top-k share ~`overlap` of their blocks across siblings."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = L // block
    kb = max(1, topk // block)
    perm = torch.randperm(nb, generator=g)
    shared, rest = perm[:kb], perm[kb:]
    n_sh = round(overlap * kb)  # each sibling: n_sh shared blocks + (kb - n_sh) of its own
    scores = torch.rand(n, L, generator=g) * 0.1
    for i in range(n):
        own = rest[torch.randperm(rest.numel(), generator=g)[: kb - n_sh]]
        pick = torch.cat([shared[:n_sh], own])
        tok = (pick[:, None] * block + torch.arange(block)).flatten()
        scores[i, tok] += 1.0
    return scores.to(device)


DEVICE = "cuda"  # tests set "cpu" to run the replay paths end to end (timings then mean nothing)


def time_ms(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    if DEVICE != "cuda":
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        return 1000 * (time.perf_counter() - t) / iters
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def replay(sweep_dir, block_sizes, iters, out, dims):
    """Time each mode on every saved (run, step, layer) selection. Resumable per run: rows for runs
    already in `out` are kept and those runs skipped."""
    hq, hkv, d, hi, di = dims
    files = sorted(glob.glob(os.path.join(sweep_dir, "data", "overlap_*_selections.pt")))
    if not files:
        sys.exit(f"no *_selections.pt under {sweep_dir}/data (run a sweep with save_selections: true)")
    rows, done = [], set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        done = {r["run"] for r in rows}
    dev, dt = DEVICE, torch.bfloat16
    for path in files:
        run = os.path.basename(path)[len("overlap_"):-len("_selections.pt")]
        if run in done:
            print(f"{run}: already in {out}; skipping", flush=True)
            continue
        sel = torch.load(path)
        P, n, k, idx = sel["prefix_tokens"], sel["siblings"], sel["topk"], sel["idx"]
        meta = dict(run=run, workload=sel["workload"], doc=sel["doc"] or "", siblings=n, prefix_tokens=P,
                    topk=k, seed=sel["seed"])
        t_run = time.time()
        grp = synthetic_group(n, P, hq, hkv, d, hi, di, 0, dev, dt)
        common = lambda: (grp["q"], grp["k"], grp["v"], grp["ks"], grp["vs"])
        # mode-independent of the selection: dense attention and the indexer scan
        dense = {m: time_ms(lambda m=m: decode_step(m, *common()), iters=iters) for m in ("hydragen", "per_request_dense")}
        idx_b = time_ms(lambda: indexer_scores(grp["qi"], grp["w"], grp["ki"]), iters=iters)
        idx_r = time_ms(lambda: [indexer_scores(grp["qi"][i:i+1], grp["w"][i:i+1], grp["ki"]) for i in range(n)],
                        iters=iters)
        new = []
        for si, step in enumerate(sel["steps"]):
            for layer in range(idx.shape[1]):
                mask = selection_mask(idx[si, layer].to(dev, torch.long), P)
                scores = mask.float()  # top-k of these scores is exactly the saved selection
                base = dict(meta, step=step, layer=layer, union_tokens=int(mask.any(0).sum()),
                            uf_blk_orig=round(float(block_sets(mask, sel["block_size"]).any(0).sum()
                                                    / block_sets(mask, sel["block_size"]).float().sum(1).mean()), 4))
                for mode in ("hydragen", "per_request_dense"):
                    new.append(dict(base, mode=mode, block_size=0, attn_ms=round(dense[mode], 4), indexer_ms=0.0,
                                    tokens_loaded=P if mode == "hydragen" else n * P, max_abs_diff=""))
                kw = dict(topk=k, scores=scores)
                ref_out, _ = decode_step("per_request_sparse", *common(), block_size=1, **kw)
                ms = time_ms(lambda: decode_step("per_request_sparse", *common(), block_size=1, **kw), iters=iters)
                new.append(dict(base, mode="per_request_sparse", block_size=1, attn_ms=round(ms, 4),
                                indexer_ms=round(idx_r, 4), tokens_loaded=n * k, max_abs_diff=0.0))
                for B in block_sizes:
                    out_b, st = decode_step("sibyl", *common(), block_size=B, **kw)
                    ms = time_ms(lambda: decode_step("sibyl", *common(), block_size=B, **kw), iters=iters)
                    new.append(dict(base, mode="sibyl", block_size=B, attn_ms=round(ms, 4), indexer_ms=round(idx_b, 4),
                                    tokens_loaded=min(st["union_blocks"] * B, P),
                                    max_abs_diff=float((out_b - ref_out).abs().max())))
        rows += new
        _write_rows(rows, out)  # after every run, so an interrupted job keeps what it finished
        print(f"{run}: {len(new)} rows in {time.time() - t_run:.0f}s", flush=True)
        del grp
        torch.cuda.empty_cache()
    print(f"wrote {len(rows)} rows to {out}")


def replay_shards(sweep_dir, shard_counts, block_sizes, iters, out, dims):
    """Split the prefix into d token-range shards and time union gather on each, for every saved
    (run, step, layer) selection. One row per (run, step, layer, block size, d). Resumable per run."""
    hq, hkv, d_head, hi, di = dims
    files = sorted(glob.glob(os.path.join(sweep_dir, "data", "overlap_*_selections.pt")))
    rows, done = [], set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        done = {r["run"] for r in rows}
    dev, dt = DEVICE, torch.bfloat16
    for path in files:
        run = os.path.basename(path)[len("overlap_"):-len("_selections.pt")]
        if run in done:
            print(f"{run}: already in {out}; skipping", flush=True)
            continue
        sel = torch.load(path)
        P, n, idx = sel["prefix_tokens"], sel["siblings"], sel["idx"]
        meta = dict(run=run, workload=sel["workload"], doc=sel["doc"] or "", siblings=n, prefix_tokens=P,
                    topk=sel["topk"], seed=sel["seed"])
        t_run = time.time()
        grp = synthetic_group(n, P, hq, hkv, d_head, hi, di, 0, dev, dt)
        q, k, v = grp["q"], grp["k"], grp["v"]
        new = []
        for si, step in enumerate(sel["steps"]):
            for layer in range(idx.shape[1]):
                mask = selection_mask(idx[si, layer].to(dev, torch.long), P)
                for B in block_sizes:
                    ref, _, st = union_gather_sparse(q, k, v, mask, B)
                    one = time_ms(lambda: union_gather_sparse(q, k, v, mask, B), iters=iters)
                    for d in shard_counts:
                        parts = shard_partials(q, k, v, mask, d, B)
                        outs, lses = torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts])
                        merged, _ = merge_many(outs, lses)
                        ms = [time_ms(lambda lo=lo, end=end: union_gather_sparse(
                                  q, k[:, lo:end], v[:, lo:end], mask[:, lo:end], B), iters=iters)
                              for lo, end in (p[3] for p in parts)]
                        tok = [p[2]["tokens_gathered"] for p in parts]
                        new.append(dict(meta, step=step, layer=layer, block_size=B, shards=d,
                                        unsharded_ms=round(one, 4), shard_max_ms=round(max(ms), 4),
                                        shard_mean_ms=round(sum(ms) / d, 4),
                                        merge_ms=round(time_ms(lambda: merge_many(outs, lses), iters=iters), 4),
                                        tokens_unsharded=st["tokens_gathered"], tokens_max=max(tok),
                                        tokens_mean=round(sum(tok) / d, 1), tokens_total=sum(tok),
                                        merge_bytes=n * hq * (d_head + 1) * 4,
                                        max_abs_diff=float((merged - ref).abs().max())))
        rows += new
        _write_rows(rows, out)
        print(f"{run}: {len(new)} shard rows in {time.time() - t_run:.0f}s", flush=True)
        del grp
        torch.cuda.empty_cache()
    print(f"wrote {len(rows)} shard rows to {out}")


def indexer_bench(prefix_lens, sibling_counts, iters, out, hi, di, topk_ratio=1 / 32):
    """Indexer cost of one decode step (one layer). Batched: ONE scan of the shared prefix's indexer keys
    for all n siblings. Two per-request baselines: a loop of n scans over the shared keys (n kernel
    launches), and one batched kernel over n separate copies of the keys (what n requests that do not share
    a prefix cache read: same bytes as n scans, no launch overhead). Top-k is timed on its own; every mode
    pays it per sibling."""
    if os.path.exists(out):
        print(f"{out} exists; skipping the indexer benchmark (delete it to re-run)")
        return
    dev, dt = DEVICE, torch.bfloat16
    g = torch.Generator(device="cpu").manual_seed(0)
    r = lambda *sh: torch.randn(*sh, generator=g).to(dev, dt)
    rows = []
    for L in prefix_lens:
        ki = r(L, di)
        for n in sibling_counts:
            qi, w = r(n, hi, di), r(n, hi).abs()
            row = dict(prefix_tokens=L, siblings=n, index_heads=hi, index_dim=di, key_bytes=L * di * 2)
            try:
                kc = ki.expand(n, L, di).contiguous()
                copies = lambda: torch.einsum("nh,nhl->nl", w, torch.relu(torch.einsum("nhd,nld->nhl", qi, kc)))
                scores = indexer_scores(qi, w, ki)
                row.update(batched_ms=round(time_ms(lambda: indexer_scores(qi, w, ki), iters=iters), 4),
                           loop_ms=round(time_ms(lambda: [indexer_scores(qi[i:i+1], w[i:i+1], ki)
                                                          for i in range(n)], iters=iters), 4),
                           copies_ms=round(time_ms(copies, iters=iters), 4),
                           topk_ms=round(time_ms(lambda: select_topk(scores, round(topk_ratio * L)),
                                                 iters=iters), 4),
                           max_abs_diff=float((scores.float() - copies().float()).abs().max()))
                del kc
            except torch.OutOfMemoryError:
                row.update(batched_ms=float("nan"), loop_ms=float("nan"), copies_ms=float("nan"),
                           topk_ms=float("nan"), max_abs_diff="")
            torch.cuda.empty_cache()
            rows.append(row)
            print(row, flush=True)
    _write_rows(rows, out)
    print(f"wrote {len(rows)} indexer rows to {out}")


def _write_rows(rows, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cols = list(rows[0])
    with open(out + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(out + ".tmp", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", metavar="SWEEP_DIR", help="time real saved selections instead of synthetic ones")
    ap.add_argument("--replay-block-sizes", type=int, nargs="+", default=[1, 16, 32, 64, 128])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--shards", type=int, nargs="*", default=[],
                    help="with --replay: also time token-range shards of the prefix (bench/shards.csv)")
    ap.add_argument("--shard-block-sizes", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--indexer", action="store_true", help="time batched vs per-request indexer scans")
    ap.add_argument("--indexer-prefix-lens", type=int, nargs="+", default=[16384, 65536, 131072])
    ap.add_argument("--indexer-siblings", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--prefix-lens", type=int, nargs="+", default=[16384, 65536])
    ap.add_argument("--siblings", type=int, nargs="+", default=[8])
    ap.add_argument("--overlaps", type=float, nargs="+", default=[0.3, 0.7, 0.9])
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--suffix", type=int, default=256)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--out", default="results/bench_decode.csv")
    a = ap.parse_args()
    dev, dt = DEVICE, torch.bfloat16
    hq, hkv, d, hi, di = 32, 8, 128, 64, 128  # Llama-3.1-8B attention; DSA-like indexer
    if a.replay or a.indexer:
        if a.replay:
            out = a.out if a.out != ap.get_default("out") else os.path.join(a.replay, "bench", "replay.csv")
            replay(a.replay, a.replay_block_sizes, a.iters, out, (hq, hkv, d, hi, di))
            if a.shards:
                replay_shards(a.replay, a.shards, a.shard_block_sizes, a.iters,
                              os.path.join(a.replay, "bench", "shards.csv"), (hq, hkv, d, hi, di))
        if a.indexer:
            out = os.path.join(a.replay, "bench", "indexer.csv") if a.replay else "results/bench/indexer.csv"
            indexer_bench(a.indexer_prefix_lens, a.indexer_siblings, a.iters, out, hi, di)
        return

    rows = []
    for L in a.prefix_lens:
        for n in a.siblings:
            grp = synthetic_group(n, L, hq, hkv, d, hi, di, a.suffix, dev, dt)
            t_idx_batched = time_ms(lambda: indexer_scores(grp["qi"], grp["w"], grp["ki"]))
            t_idx_per_req = time_ms(lambda: [indexer_scores(grp["qi"][i:i+1], grp["w"][i:i+1], grp["ki"])
                                             for i in range(n)])
            for o in a.overlaps:
                sc = overlap_scores(n, L, a.topk, o, a.block_size, dev)
                for mode in a.modes:
                    if mode in ("hydragen", "per_request_dense") and o != a.overlaps[0]:
                        continue  # dense modes don't depend on overlap
                    kw = dict(topk=a.topk, block_size=a.block_size, scores=sc)
                    fn = lambda: decode_step(mode, grp["q"], grp["k"], grp["v"], grp["ks"], grp["vs"], **kw)
                    try:
                        ms = time_ms(fn)
                        _, st = fn()
                    except torch.OutOfMemoryError:
                        ms, st = float("nan"), {}
                        torch.cuda.empty_cache()
                    idx_ms = {"sibyl": t_idx_batched, "per_request_sparse": t_idx_per_req}.get(mode, 0.0)
                    row = dict(prefix_len=L, siblings=n, overlap=o if "sparse" in mode or mode == "sibyl" else "",
                               mode=mode, attn_ms=round(ms, 3), indexer_ms=round(idx_ms, 3),
                               total_ms=round(ms + idx_ms, 3),
                               blocks_fetched=st.get("blocks_fetched", ""),
                               union_blocks=st.get("union_blocks", ""))
                    rows.append(row)
                    print(row, flush=True)
            del grp
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
