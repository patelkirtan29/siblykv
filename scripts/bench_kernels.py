"""Phase B, Task 5: one decode step of attention over a shared prefix, SibylKV vs FlashInfer.

Replays real page selections recorded by eval_sparse_decode.py --save-pages (64K, Qwen2.5-7B-1M head
shapes) on random K/V of that shape, for the first n siblings and a few layers, and times:

  fi_per_request        FlashInfer decode, every sibling over the whole prefix              (dense)
  fi_shared             FlashInfer prefill, all siblings' queries over the prefix at once   (dense; FlashInfer's
                        cascade shared level)
  hydragen              Hydragen's prefix attention: all siblings' queries batched into one FlashAttention-2
                        call over the dense prefix (PyTorch SDPA flash backend; GQA groups folded into query rows) (dense)
  fi_per_request_sparse per-sibling indexer scan + top-k + FlashInfer decode on its own pages (sparse, no sharing)
  sibyl                 batched indexer (one scan) + top-k + union-gather kernel, own pages  (SibylKV)
  sibyl_union           same, every sibling attends to the whole union                     (SibylKV, union_blk)

Selections come from the recording, not from the timed indexer (random weights): the indexer/top-k/page
expansion is timed only for its cost. Every sibyl result is checked against fi_per_request_sparse (same
pages, same math). Median and IQR of 20 CUDA-event timings after 5 warm-ups.

--select tokens (default) times the sibyl selection as batched indexer -> top-k over P tokens -> token mask
  -> pages_from_tokens. --select pages times it as the fused indexer + per-page max
  (kernels.indexer.batched_index_page_scores) -> top-m over pages (select.topk_pages), with each sibling's
  budget m = its recorded page count; the token scores and token mask are never materialised. Before timing,
  the page path is checked against the token path on this step's random scores (at the token path's own
  per-sibling page counts). fi_per_request_sparse keeps the token path either way.
--cuda-graphs captures every timed callable (selection and attention, all methods, FlashInfer and Hydragen
  included) in a torch.cuda.CUDAGraph after warm-up and times graph replay, so per-launch CPU overhead drops
  out for every method alike. A graph cannot hold union_decode's nonzero (host sync), so with graphs the sibyl
  attention gets its page plan (paged.union_plan) built before capture, like FlashInfer's plan() which is
  outside the timed region in both modes; --graph-union dense instead builds a fixed-size plan inside the
  graph (every page listed, unselected ones skipped in-kernel). Captured outputs are re-checked against
  FlashInfer. A method whose capture fails is timed eagerly and marked graphs=eager-fallback in the CSV.
--kv-dtype fp8 stores the prefix pages in float8_e4m3fn (per-tensor K/V scales, sibylkv.kv_fp8) for the
  FlashInfer methods (fi_per_request, fi_shared, fi_per_request_sparse, sibyl_fi_union); the query stays bf16.
  The Triton methods (sibyl, sibyl_union) and hydragen (SDPA FA2) have no fp8 KV path and keep bf16. The
  correctness checks above keep running on a bf16 FlashInfer copy at 2e-2; in addition fp8 sibyl_fi_union must
  be within 5e-2 of bf16 union_decode(attend="union") (column fp8_union_err).
--kv-dtype fp8_token_head is the same with one fp32 scale per (token, kv head) (FlashInfer use_token_head_sf /
  kv_cache_sf, fa2 backend), same methods, same checks (fp8_union_err <= 5e-2); its kv_bytes include the scales.
The CSV records select (tokens/pages), graphs (no/yes/eager-fallback), kv_dtype (what that method's prefix was
actually stored in: bf16, fp8 or fp8_token_head) and kv_bytes (that storage, K + V, plus per-token scales) per
row; without the new flags the timings are taken exactly as before.

Crossover grid (model-free, no recordings needed; sibylkv.synth_select):
  without --replay, selections are synthetic over --prefix-lens (page --page, round(--budget-frac * num_pages) pages
  per sibling) with a controlled union factor u = |union| / pages per sibling: --overlap low/mid/high (u = 3.5 / 2 /
  1.25, clamped to n) and/or --union-factor X. With --replay, --overlap recorded (default) replays the recording
  and the synthetic levels use its prefix length and page size. --kv-dtype takes several values (the grid once per
  value; non-FlashInfer methods, bf16 either way, are timed in the first pass only), --methods restricts the timed
  methods, --warmup/--iters set the timing. Every row also has world (1), overlap_mode, union_factor (achieved),
  union_factor_req, comm_ms (0) and step_ms (= total_ms), the columns bench_sharded.py writes for d > 1.

  python scripts/bench_kernels.py --replay results/sparse_decode/qwen7b1m_64k_pages/*_pages.pt
  python scripts/bench_kernels.py --replay ... --select pages --cuda-graphs --out results/bench_kernels/x.csv
  python scripts/bench_kernels.py --replay ... --kv-dtype fp8 --out results/bench_kernels/x_fp8.csv
  python scripts/bench_kernels.py --replay ... --kv-dtype fp8_token_head --out results/bench_kernels/x_fp8th.csv
  python scripts/bench_kernels.py --prefix-lens 65536 131072 262144 --overlap low mid high --methods sibyl_fi_union \
      --kv-dtype bf16 fp8_token_head --select pages --cuda-graphs --layers 0 --out results/crossover/h100_w1.csv
"""
import argparse
import csv
import itertools
import math
import os
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.baselines import KV_DTYPES, FlashInferBaselines  # noqa: E402
from sibylkv.kv_fp8 import kv_bytes  # noqa: E402
from sibylkv.paged import PagedPrefix, pages_from_tokens, union_plan  # noqa: E402
from sibylkv.select import topk_pages  # noqa: E402
from sibylkv.synth_select import add_synth_args, iter_sources, overlap_modes, selection, union_factor  # noqa: E402

METHODS = ("fi_per_request", "fi_shared", "hydragen", "fi_per_request_sparse", "sibyl", "sibyl_union",
           "sibyl_fi_union")
FI_METHODS = ("fi_per_request", "fi_shared", "fi_per_request_sparse", "sibyl_fi_union")


def timed(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2], ts[len(ts) // 4], ts[(3 * len(ts)) // 4]


def graphed(fn, warmup=3):
    """Warm fn up on a side stream, capture one call in a CUDA graph. -> (replay, static output of the capture)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    return graph.replay, out


def prepare(fn, use_graphs, label):
    """-> (callable to time, graphs column, static output or None). Falls back to eager if capture fails."""
    if not use_graphs:
        return fn, "no", None
    try:
        replay, out = graphed(fn)
        return replay, "yes", out
    except Exception as e:  # noqa: BLE001 - report and keep the race going
        torch.cuda.synchronize()
        print(f"  [{label}] CUDA-graph capture failed ({type(e).__name__}: {e}); timing eagerly", flush=True)
        return fn, "eager-fallback", None


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", nargs="+", default=None,
                    help="*_pages.pt selection recordings; without it, synthetic selections over --prefix-lens")
    ap.add_argument("--siblings", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 13, 27])
    ap.add_argument("--step-index", type=int, default=2, help="which recorded decode step (0,32,64,127 -> 0..3)")
    ap.add_argument("--q-heads", type=int, default=28)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--index-heads", type=int, default=16)
    ap.add_argument("--index-dim", type=int, default=64)
    ap.add_argument("--select", choices=["tokens", "pages"], default="tokens",
                    help="sibyl selection: token top-k + token mask + pages_from_tokens (default), or fused "
                         "indexer page-max + top-m pages")
    ap.add_argument("--cuda-graphs", action="store_true",
                    help="capture every timed callable (all methods) in a CUDA graph and time replay")
    ap.add_argument("--graph-union", choices=["compact", "dense"], default="compact",
                    help="with --cuda-graphs: sibyl page plan built before capture (compact) or inside it (dense)")
    ap.add_argument("--kv-dtype", choices=list(KV_DTYPES), nargs="+", default=["bf16"],
                    help="prefix KV storage for the FlashInfer methods (Triton methods and hydragen stay bf16). "
                         "Several values: the grid once per value; non-FlashInfer methods are timed in the first only")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS), help="methods to time")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="seed of the synthetic selections")
    ap.add_argument("--out", default=None)
    add_synth_args(ap)
    a = ap.parse_args(argv)
    a.kv_dtypes = list(dict.fromkeys(a.kv_dtype))
    a.kv_dtype = a.kv_dtypes[0]
    try:
        overlap_modes(a)
    except ValueError as e:
        ap.error(str(e))
    return a


def main(argv=None):
    a = parse_args(argv)
    # Triton kernels: imported here so the CLI can be parsed (and tested) on a machine without Triton
    from sibylkv.kernels.indexer import batched_index_page_scores, batched_index_scores
    from sibylkv.kernels.union_decode import union_decode
    modes = overlap_modes(a)
    dev = "cuda"
    gpu = torch.cuda.get_device_name()
    hq, hkv, d = a.q_heads, a.kv_heads, a.head_dim
    scale = 1.0 / math.sqrt(d)
    g = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for kv_dtype in a.kv_dtypes:
        for src in iter_sources(a):
            setting, P, page, topk = src.setting, src.prefix_len, src.page, src.topk
            K = torch.randn(hkv, P, d, device=dev, generator=g).bfloat16()
            V = torch.randn(hkv, P, d, device=dev, generator=g).bfloat16()
            pp = PagedPrefix.from_dense(K, V, page)
            ki = torch.randn(P, a.index_dim, device=dev, generator=g).bfloat16()
            Kd, Vd = K[None], V[None]                    # [1, Hkv, P, D] for Hydragen's dense prefix
            del K, V
            for n in a.siblings:
                q = torch.randn(n, hq, d, device=dev, generator=g).bfloat16()
                qi = torch.randn(n, a.index_heads, a.index_dim, device=dev, generator=g).bfloat16()
                wi = torch.randn(n, a.index_heads, device=dev, generator=g)
                fi = FlashInferBaselines(pp, n, hq, scale, kv_dtype=kv_dtype)
                # bf16 FlashInfer for the correctness references (the same object when timing bf16)
                fi_ref = fi if kv_dtype == "bf16" else FlashInferBaselines(pp, n, hq, scale)
                if "fi_per_request" in a.methods:
                    fi.plan_per_request()
                if "fi_shared" in a.methods or "hydragen" in a.methods:
                    fi.plan_shared()
                    if fi_ref is not fi:
                        fi_ref.plan_shared()
                for layer, mode in itertools.product(a.layers, modes):
                    got = selection(src, n, layer, a.step_index, mode, a.seed)
                    if got is None:                          # recording has fewer than n siblings
                        continue
                    sel, uf_req = got[0].to(dev), got[1]
                    fi.plan_per_request_sparse(sel)
                    if fi_ref is not fi:
                        fi_ref.plan_per_request_sparse(sel)
                        fi_ref.plan_shared_union(sel)
                    for _ in range(2):
                        fi.plan_shared_union(sel)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        fi.plan_shared_union(sel)
                    torch.cuda.synchronize()
                    plan_ms = (time.perf_counter() - t0) * 100     # wall-clock ms per plan (host side, reported)
                    fi.plan_shared_union(sel)

                    def select_batched():
                        s = batched_index_scores(qi, wi, ki)
                        tok = torch.zeros_like(s, dtype=torch.bool).scatter_(1, s.topk(topk, 1).indices, True)
                        return pages_from_tokens(tok, page)

                    budget = sel.sum(1)                       # recorded pages per sibling
                    max_budget = int(budget.max())

                    def select_pages():
                        return topk_pages(batched_index_page_scores(qi, wi, ki, page), budget, max_budget=max_budget)

                    def select_per_request():
                        out = []
                        for i in range(n):
                            s = batched_index_scores(qi[i:i + 1], wi[i:i + 1], ki)
                            tok = torch.zeros_like(s, dtype=torch.bool).scatter_(1, s.topk(topk, 1).indices, True)
                            out.append(pages_from_tokens(tok, page))
                        return torch.cat(out)

                    g_ = hq // hkv
                    # Hydragen's GQA trick: fold each KV head's query group and all siblings into the query
                    # rows, [1, Hkv, n*g, D], so FlashAttention reads K/V once per KV head, no K/V copies
                    qh = q.view(n, hkv, g_, d).permute(1, 0, 2, 3).reshape(1, hkv, n * g_, d)

                    def hydragen():
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(qh, Kd, Vd, scale=scale)

                    if layer == a.layers[0] and "hydragen" in a.methods:
                        h_out = hydragen()[0].view(hkv, n, g_, d).permute(1, 0, 2, 3).reshape(n, hq, d)
                        h_err = (h_out.float() - fi_ref.run(fi_ref.shared, q)[0]).abs().max().item()
                        assert h_err < 2e-2, f"hydragen vs FlashInfer shared mismatch {h_err:.3e}"
                    ref_out, ref_lse = fi_ref.run(fi_ref.per_request_sparse, q)
                    got_out, got_lse = union_decode(q, pp, sel, scale=scale, attend="own")
                    err = (got_out - ref_out).abs().max().item()
                    assert err < 2e-2, f"sibyl vs FlashInfer sparse mismatch {err:.3e} ({setting}, n={n}, layer {layer})"
                    u_ref = union_decode(q, pp, sel, scale=scale, attend="union")[0].float()
                    u_err = (fi_ref.run(fi_ref.shared_union, q)[0] - u_ref).abs().max().item()
                    assert u_err < 2e-2, f"FlashInfer union vs union_decode mismatch {u_err:.3e}"
                    if kv_dtype != "bf16":
                        f8_err = (fi.run(fi.shared_union, q)[0] - u_ref).abs().max().item()
                        assert f8_err <= 5e-2, f"{kv_dtype} FlashInfer union vs bf16 union_decode mismatch {f8_err:.3e}"
                    if a.select == "pages":
                        tok_sel = select_batched()
                        pg_sel = topk_pages(batched_index_page_scores(qi, wi, ki, page), tok_sel.sum(1))
                        agree = (pg_sel == tok_sel).float().mean().item()
                        assert agree >= 0.999, f"page selection vs token path agreement {agree:.4f}"
                    if a.cuda_graphs:
                        compact = a.graph_union == "compact"
                        plans = {att: union_plan(sel, att) for att in ("own", "union")} if compact else None

                        def sibyl_attend(att):
                            plan = plans[att] if compact else union_plan(sel, att, compact=False)
                            return union_decode(q, pp, sel, scale=scale, attend=att, plan=plan)
                    else:
                        def sibyl_attend(att):
                            return union_decode(q, pp, sel, scale=scale, attend=att)
                    union_pages = int(sel.any(0).sum())
                    common = dict(gpu=gpu, setting=setting, page=page, topk=topk, prefix_len=P, siblings=n, layer=layer,
                                  pages_per_sibling=round(sel.sum(1).float().mean().item(), 1),
                                  union_pages=union_pages, num_pages=pp.num_pages,
                                  group_frac_read=round(union_pages / pp.num_pages, 4), max_err_vs_fi_sparse=f"{err:.2e}",
                                  select=a.select)
                    if kv_dtype != "bf16":
                        common["fp8_union_err"] = f"{f8_err:.2e}"
                    select_sibyl = select_pages if a.select == "pages" else select_batched
                    timings = {
                        "fi_per_request": (None, lambda: fi.run(fi.per_request, q)),
                        "fi_shared": (None, lambda: fi.run(fi.shared, q)),
                        "hydragen": (None, hydragen),
                        "fi_per_request_sparse": (select_per_request, lambda: fi.run(fi.per_request_sparse, q)),
                        "sibyl": (select_sibyl, lambda: sibyl_attend("own")),
                        "sibyl_union": (select_sibyl, lambda: sibyl_attend("union")),
                        # the union read once through FlashInfer's shared-prefix kernel (every sibling attends to it)
                        "sibyl_fi_union": (select_sibyl, lambda: fi.run(fi.shared_union, q)),
                    }
                    fi_methods = FI_METHODS
                    for method, (select, attend) in timings.items():
                        if method not in a.methods:
                            continue
                        if method not in fi_methods and kv_dtype != a.kv_dtypes[0]:
                            continue                         # bf16 either way: timed in the first kv pass only
                        if method in fi_methods:
                            kv_dt, kv_b = kv_dtype, kv_bytes(fi.kv_prefix) + fi.scale_bytes
                        elif method == "hydragen":                   # dense [1, Hkv, P, D] K and V, no page padding
                            kv_dt, kv_b = "bf16", Kd.numel() * Kd.element_size() + Vd.numel() * Vd.element_size()
                        else:
                            kv_dt, kv_b = "bf16", kv_bytes(pp)
                        graphs = []
                        if select:
                            sel_fn, gs, _ = prepare(select, a.cuda_graphs, f"{method} select")
                            graphs.append(gs)
                            sel_ms = timed(sel_fn, a.warmup, a.iters)[0]
                        else:
                            sel_ms = 0.0
                        att_fn, ga, static = prepare(attend, a.cuda_graphs, f"{method} attn")
                        graphs.append(ga)
                        if method == "sibyl" and static is not None:   # the captured kernel computes the same thing
                            att_fn()
                            torch.cuda.synchronize()
                            g_err = (static[0] - ref_out).abs().max().item()
                            assert g_err < 2e-2, f"graphed sibyl vs FlashInfer sparse mismatch {g_err:.3e}"
                        att_med, att_lo, att_hi = timed(att_fn, a.warmup, a.iters)
                        gcol = "eager-fallback" if "eager-fallback" in graphs else graphs[0]
                        rows.append(dict(common, method=method, graphs=gcol, kv_dtype=kv_dt, kv_bytes=kv_b,
                                         select_ms=round(sel_ms, 4),
                                         attn_ms=round(att_med, 4), attn_iqr=f"{att_lo:.4f}-{att_hi:.4f}",
                                         total_ms=round(sel_ms + att_med, 4),
                                         # selection reused for R decode steps: its cost spread over R steps
                                         total_reuse4_ms=round(sel_ms / 4 + att_med, 4),
                                         total_reuse8_ms=round(sel_ms / 8 + att_med, 4),
                                         plan_ms=round(plan_ms, 4) if method == "sibyl_fi_union" else "",
                                         # crossover-grid columns (shared with bench_sharded; one GPU: no comm)
                                         world=1, overlap_mode=mode[0], union_factor=round(union_factor(sel), 4),
                                         union_factor_req=uf_req if uf_req is not None else "", comm_ms=0.0,
                                         step_ms=round(sel_ms + att_med, 4)))
                        print(f"{setting:22s} n={n:<2} L{layer:<2} {mode[0]:8s} {method:22s} select {sel_ms:7.3f}  attn {att_med:7.3f}"
                              f"  total {sel_ms + att_med:7.3f} ms   group reads {100 * union_pages / pp.num_pages:5.1f}%"
                              f"   select={a.select} graphs={gcol} kv={kv_dt}",
                              flush=True)
    out = pathlib.Path(a.out or f"results/bench_kernels/{gpu.replace(' ', '_')}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        # fp8_union_err exists only on non-bf16 rows: the header is every column in first-seen order
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
