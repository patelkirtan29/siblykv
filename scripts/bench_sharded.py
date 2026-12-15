"""SibylKV part 3 on real devices: one decode step of union-gather attention with the shared prefix sharded
across W ranks (GPUs), communication included. Replaces the single-GPU shard simulation.

Each rank holds a contiguous, page-aligned shard of a synthetic BF16 prefix (Qwen2.5-7B-1M shapes by default:
28 query heads, 4 KV heads, head dim 128; length and page size from the recording). It replays the page
selections recorded by eval_sparse_decode.py --save-pages (the same files bench_kernels.py --replay reads:
{setting: {page, prefix_len, topk, steps, pages[steps, layers, n, num_pages]}}), restricted to its shard,
runs attention over its pages, and merges every sibling/head across ranks with a log-sum-exp merge.

  local     --method sibyl (default): union_decode (Triton, GPU) on the rank's pages, each sibling over its own
            pages; --method sibyl_fi_union: FlashInfer's shared-prefix kernel over only the rank's UNION pages
            (FlashInferBaselines.plan_shared_union, as bench_kernels' sibyl_fi_union; every sibling attends to
            the whole union). CPU: masked reference attention (same math) -> (out, lse)
  comm      allgather:      sibylkv.sharded.gather_partials, one all-gather of the packed (out, lse)
            reduce_scatter: sibylkv.sharded.lse_reduce_scatter, all-reduce(max) + reduce-scatter; its
                            rescale/normalise math is inside the collective call, so it counts as comm and
                            merge_ms is 0
  merge     allgather only: merge_many over the W gathered partials (replicated on every rank)
  total     first to last event of the step on one rank; the reported total is the max over ranks

Optional (all off by default; the CSV records fused_merge, graphs, graph_union and select on every row):
  --fused-merge   merge with the one-launch Triton kernel (sibylkv.kernels.lse_merge.fused_lse_merge via
                  sibylkv.sharded.merge_partials) instead of merge_many. CPU always uses merge_many
                  (fused_merge=cpu-fallback); reduce_scatter rows have no separate merge (fused_merge=n/a).
  --cuda-graphs   capture local attention, and the allgather merge, each in its own torch.cuda.CUDAGraph (the
                  unsharded reference too) and time graph replay. Communication stays OUTSIDE the graphs: the
                  all-gather (or all-reduce + reduce-scatter) is an eager NCCL call between two replays. Capturing
                  c10d collectives depends on the NCCL/PyTorch build and the watchdog, and a capture that failed
                  on one rank only would hang the other, so the collective (kilobytes, latency-bound) is left
                  eager. The all-gather writes into a fixed receive buffer that the merge graph reads.
                  union_decode's plan: --graph-union compact (default, as bench_kernels) builds it once before
                  capture; dense builds a fixed-size plan inside the graph. A capture failure falls back to eager
                  (graphs=eager-fallback); on CPU graphs=cpu-eager.
  --select pages  also time page selection on each rank's shard: the fused indexer + per-page max
                  (kernels.indexer.batched_index_page_scores; a PyTorch reference on CPU) over the shard's
                  synthetic indexer keys, then the shard's top-m page scores (m = each sibling's recorded page
                  count) -> select_ms; all-gather of those W*m scores per sibling, global m-th score threshold
                  -> the shard's selected pages -> select_comm_ms. This is the exact global top-m (select_match
                  = agreement with topk_pages over the whole prefix on rank 0). unsharded_select_ms is that
                  single-GPU selection; e2e_speedup = (unsharded_select + unsharded) / (select + select_comm +
                  total), max over ranks. Attention still replays the recorded pages, as in bench_kernels.

--method sibyl_fi_union options (rows record method, kv_dtype, attn_impl, plan_ms, unsharded_plan_ms, fp8_err):
  --kv-dtype      bf16 (default) | fp8 | fp8_token_head: each rank stores its shard in that format (kv_fp8.to_fp8_paged;
                  fp8 per-tensor scales are the WHOLE prefix's, so shards hold exactly the unsharded fp8 pages) and
                  the unsharded reference on rank 0 uses the same storage, so speedup compares like with like.
                  fp8_err = max |unsharded kv_dtype - unsharded bf16| (<= --fp8-tol, 5e-2). --method sibyl is bf16 only.
  plan_ms         FlashInfer plan() is host-side: built once per (setting, n, layer), before capture and timing;
                  plan_ms = wall-clock ms per plan (mean of 10), max over ranks; unsharded_plan_ms on rank 0.
  A shard no sibling selected from returns an empty partial (lse = -inf) without planning FlashInfer.
  --graph-union does not apply (graph_union=n/a). On CPU attn_impl=reference over the dequantized prefix.

Crossover grid (model-free; sibylkv.synth_select): without --replay the selections are synthetic over --prefix-lens
(--page, --budget-frac) with a controlled union factor (--overlap low/mid/high, --union-factor X; with --replay,
--overlap recorded is the default and replays as before). Synthetic selections are seeded by (seed, length, n,
layer, factor) only, so every rank draws the same one. --kv-dtype takes several values (--method sibyl_fi_union):
the grid runs once per value. Every row also has overlap_mode, union_factor (achieved), union_factor_req,
pages_per_sibling, attn_ms (local + merge, max over ranks) and step_ms (select + select_comm + total, max over
ranks: the whole step; total_ms keeps its meaning, the step WITHOUT selection), as bench_kernels.py writes for d=1.

World size comes from torch.distributed (torchrun --nproc_per_node 2 or 4; any W <= num_pages works).

Captured graphs read, by address, tensors made outside the capture (union_decode's compact plan, FlashInfer plan
buffers): prepare() keeps the captured callable alive with the replay. Before that fix the compact plan was freed
as soon as prepare() returned, its memory was reused, and --cuda-graphs --graph-union compact replay gathered
garbage page ids ("illegal memory access", seen on rank 1 of 2).

Timings: CUDA events (perf_counter on CPU), ranks aligned with a barrier before every iteration, median of
--iters after --warmup. unsharded_ms is the same attention on rank 0 alone over the whole prefix;
speedup = unsharded_ms / total_ms. The merged output is checked against that unsharded output
(max |diff| <= --tol). Rank 0 writes results/bench_sharded/<gpu>_<world>.csv.

  torchrun --nproc_per_node=2 scripts/bench_sharded.py --replay results/sparse_decode/qwen7b1m_64k_pages/*_pages.pt
  torchrun --nproc_per_node=2 scripts/bench_sharded.py --replay ... --fused-merge --cuda-graphs --select pages
  torchrun --nproc_per_node=4 scripts/bench_sharded.py --replay ... --method sibyl_fi_union --kv-dtype fp8_token_head \
      --fused-merge --cuda-graphs --select pages
  torchrun --nproc_per_node=2 scripts/bench_sharded.py --cpu ...     # gloo + reference attention (tests)
  torchrun --nproc_per_node=4 scripts/bench_sharded.py --prefix-lens 65536 131072 262144 --overlap low mid high \
      --method sibyl_fi_union --kv-dtype bf16 fp8_token_head --select pages --fused-merge --cuda-graphs --layers 0
"""
import argparse
import csv
import itertools
import math
import os
import pathlib
import statistics
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.attention import masked_attention  # noqa: E402
from sibylkv.baselines import KV_DTYPES  # noqa: E402
from sibylkv.indexer import indexer_scores  # noqa: E402
from sibylkv.paged import PagedPrefix, union_plan  # noqa: E402
from sibylkv.select import page_max, topk_pages  # noqa: E402
from sibylkv.sharded import gather_partials, lse_reduce_scatter, merge_partials, shard_bounds  # noqa: E402
from sibylkv.synth_select import add_synth_args, iter_sources, overlap_modes, selection, union_factor  # noqa: E402

COLLECTIVES = ("allgather", "reduce_scatter")
METHODS = ("sibyl", "sibyl_fi_union")


class Marks:
    """Timestamps within one step: CUDA events on GPU, perf_counter on CPU. deltas() -> ms between marks."""

    def __init__(self, cuda):
        self.cuda, self.t = cuda, []

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.t.append(e)
        else:
            self.t.append(time.perf_counter())

    def deltas(self):
        if self.cuda:
            torch.cuda.synchronize()
            return [a.elapsed_time(b) for a, b in zip(self.t, self.t[1:])]
        return [(b - a) * 1e3 for a, b in zip(self.t, self.t[1:])]


class _NoMarks:
    def mark(self):
        pass


def make_attend(prefix, cuda, scale):
    """fn(q, sel, plan=None) -> (out, lse) over `prefix` restricted per sibling to its selected pages
    sel [n, num_pages]. plan: union_decode's (union, hits) from union_plan(sel, "own"); ignored on CPU."""
    if cuda:
        from sibylkv.kernels.union_decode import union_decode
        return lambda q, sel, plan=None: union_decode(q, prefix, sel, scale=scale, attend="own", plan=plan)
    K, V = prefix.to_dense()

    def attend(q, sel, plan=None):
        tok = sel.repeat_interleave(prefix.page, dim=1)[:, : prefix.length]
        return masked_attention(q, K, V, tok, scale)

    return attend


def fp8_tensor_scales(prefix):
    """(k_scale, v_scale) that kv_fp8.to_fp8_paged(prefix) (per-tensor) would pick: max|x| / 448, 1.0 if all zero."""
    from sibylkv.kv_fp8 import E4M3_MAX
    amax = [float(x.abs().max()) if x.numel() else 0.0 for x in (prefix.k, prefix.v)]
    return tuple(m / E4M3_MAX if m > 0 else 1.0 for m in amax)


def fp8_with_scales(prefix, k_scale, v_scale):
    """Per-tensor fp8 pages with GIVEN scales (kv_fp8._fp8's rounding): a shard quantized with the whole prefix's
    scales is bit-identical to those pages of to_fp8_paged(whole prefix)."""
    from sibylkv.kv_fp8 import E4M3_MAX

    def q(x, sc):
        return (x.float() / sc).clamp_(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)

    return PagedPrefix(q(prefix.k, k_scale), q(prefix.v, v_scale), prefix.page, prefix.length)


def dequantized(prefix, kv_dtype, tensor_scales=None):
    """The prefix as kv_dtype would store it, dequantized to fp32 (CPU reference for the FlashInfer fp8 paths)."""
    if kv_dtype == "bf16":
        return PagedPrefix(prefix.k.float(), prefix.v.float(), prefix.page, prefix.length)
    from sibylkv.kv_fp8 import to_fp8_paged
    gran = "token_head" if kv_dtype == "fp8_token_head" else "tensor"
    if gran == "tensor" and tensor_scales is not None:
        q8, (ks, vs) = fp8_with_scales(prefix, *tensor_scales), tensor_scales
    else:
        q8, ks, vs = to_fp8_paged(prefix, granularity=gran)
    if gran == "token_head":
        ks, vs = ks[..., None], vs[..., None]
    return PagedPrefix(q8.k.float() * ks, q8.v.float() * vs, prefix.page, prefix.length)


class UnionAttend:
    """--method sibyl_fi_union on one prefix (a rank's shard, or the whole prefix for the unsharded reference):
    every sibling attends to every page ANY sibling selected on this prefix (union attend), the union read once for
    all siblings. Over the shards, the union of the local unions is the global union, so merging the per-shard
    (out, lse) gives the unsharded union attention exactly.

    GPU: FlashInfer's shared-prefix kernel over only the union pages (FlashInferBaselines.plan_shared_union, as
    bench_kernels' sibyl_fi_union), with this prefix stored in kv_dtype (FlashInferBaselines runs
    kv_fp8.to_fp8_paged on it). With "fp8", tensor_scales=(k_scale, v_scale) of the WHOLE prefix (fp8_tensor_scales)
    replaces the shard's own per-tensor scales: a layer's KV is quantized once, as a whole, so every shard stores
    exactly the unsharded fp8 pages and sharded vs unsharded compare like with like (per-shard scales would differ
    from the unsharded ones by a few percent). "fp8_token_head" scales are per token, identical either way. Each
    instance owns its FlashInfer workspace, so a shard's plan never overwrites another's.
    CPU (no FlashInfer): masked reference attention over this prefix dequantized from kv_dtype, the same math.
    plan(sel) builds the plan (host side, outside timing) and returns its wall-clock ms; call(q) -> (out [n,Hq,D]
    fp32, lse [n,Hq] fp32 natural log). An empty union gives out 0, lse -inf (an empty partial), like
    union_decode, without planning FlashInfer over zero pages."""

    def __init__(self, prefix, n, hq, scale, kv_dtype, cuda, tensor_scales=None):
        self.cuda, self.n, self.hq, self.d, self.scale = cuda, n, hq, prefix.k.shape[-1], scale
        self.page, self.length = prefix.page, prefix.length
        self.dev = prefix.k.device
        self.empty = True
        if cuda:
            from sibylkv.baselines import FlashInferBaselines
            self.fi = FlashInferBaselines(prefix, n, hq, scale, kv_dtype=kv_dtype)
            if kv_dtype == "fp8" and tensor_scales is not None:
                fi = self.fi
                fi.kv_prefix = fp8_with_scales(prefix, *tensor_scales)
                fi.kv = (fi.kv_prefix.k, fi.kv_prefix.v)
                fi.run_scales = dict(k_scale=tensor_scales[0], v_scale=tensor_scales[1])
        else:
            self.K, self.V = dequantized(prefix, kv_dtype, tensor_scales).to_dense()

    def _plan_once(self, sel):
        if self.cuda:
            self.fi.plan_shared_union(sel)
        else:
            union = sel.any(0, keepdim=True).expand(self.n, -1)
            self.tok = union.repeat_interleave(self.page, dim=1)[:, : self.length]

    def plan(self, sel, reps=10):
        self.empty = not bool(sel.any())
        if self.empty:
            return 0.0
        for _ in range(2):
            self._plan_once(sel)
        if self.cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            self._plan_once(sel)                    # the last one is the plan that runs
        if self.cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / reps

    def __call__(self, q):
        if self.empty:
            return (torch.zeros(self.n, self.hq, self.d, device=self.dev),
                    torch.full((self.n, self.hq), float("-inf"), device=self.dev))
        if self.cuda:
            return self.fi.run(self.fi.shared_union, q)
        return masked_attention(q.float(), self.K, self.V, self.tok, self.scale)


def shard_prefix(full, plo, phi):
    """Pages [plo, phi) of a PagedPrefix as this rank's own PagedPrefix (positions relative to the shard).
    clone, not contiguous: a dim-0 slice of contiguous pages is already contiguous, so .contiguous() would return a
    view that keeps the WHOLE prefix's storage alive on every rank (2x memory at world 2, Nexus job 8680455)."""
    length = min(phi * full.page, full.length) - plo * full.page
    return PagedPrefix(full.k[plo:phi].clone(), full.v[plo:phi].clone(), full.page, length)


def graphed(fn, warmup=3):
    """Warm fn up on a side stream, capture one call in a CUDA graph -> (replay, static output of the capture)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # thread_local: the NCCL watchdog thread may query its events while this thread captures
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        out = fn()
    torch.cuda.synchronize()
    return graph.replay, out


def prepare(fn, use_graphs, label):
    """-> (callable returning fn's outputs, status). With graphs: replay + the capture's static outputs (overwritten
    by the next replay); a failed capture falls back to fn (status eager-fallback). Captures hold no collective,
    so a failure on one rank cannot hang the others."""
    if not use_graphs:
        return fn, "no"
    try:
        replay, out = graphed(fn)
    except Exception as e:  # noqa: BLE001 - report and keep the benchmark going
        torch.cuda.synchronize()
        print(f"  [{label}] CUDA-graph capture failed ({type(e).__name__}: {e}); timing eagerly", flush=True)
        return fn, "eager-fallback"

    def run():
        replay()
        return out

    # The graph reads, by address, every tensor fn closed over and allocated OUTSIDE the capture (union_decode's
    # compact plan, a FlashInfer wrapper's plan buffers, q, the shard). Nothing else may own them: if fn died here
    # they would return to the caching allocator, get reused, and replay would gather garbage page indices
    # (the "illegal memory access" seen with --graph-union compact on rank 1). Keep fn alive with the replay.
    run.keepalive = fn
    return run, "yes"


def make_page_scores(cuda, page):
    """fn(qi [n,Hi,Di], wi [n,Hi], ki [P,Di]) -> page_scores [n, ceil(P/page)]: the fused Triton scan on GPU,
    page_max(indexer_scores) on CPU."""
    if cuda:
        from sibylkv.kernels.indexer import batched_index_page_scores
        return lambda qi, wi, ki: batched_index_page_scores(qi, wi, ki, page)
    return lambda qi, wi, ki: page_max(indexer_scores(qi.float(), wi.float(), ki.float()), page)


def _all_gather_cat(x):
    """All ranks' x [n, k] -> [n, W*k] (one all-gather; list fallback for gloo builds without the tensor API)."""
    world = dist.get_world_size()
    buf = torch.empty((world, *x.shape), dtype=x.dtype, device=x.device)
    try:
        dist.all_gather_into_tensor(buf, x.contiguous())
    except (RuntimeError, NotImplementedError, AttributeError):
        parts = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(parts, x.contiguous())
        buf = torch.stack(parts)
    return buf.permute(1, 0, 2).reshape(x.shape[0], -1)


def timed_steps(step, cuda, warmup, iters, barrier=True):
    """Run step(marks) warmup + iters times; per-interval medians (ms) and the median of the step total."""
    for _ in range(warmup):
        step(_NoMarks())
    rows = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        if barrier:
            dist.barrier()
            if cuda:
                torch.cuda.synchronize()
        m = Marks(cuda)
        step(m)
        d = m.deltas()
        rows.append(d + [sum(d)])
    return [statistics.median(col) for col in zip(*rows)]


def _max_err(a, b):
    return float((a.float().cpu() - b.float().cpu()).abs().max()) if a.numel() else 0.0


def _lse_err(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    fin = torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), fin):
        return float("inf")
    return float((a[fin] - b[fin]).abs().max()) if fin.any() else 0.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", nargs="+", default=None,
                    help="*_pages.pt selection recordings; without it, synthetic selections over --prefix-lens")
    ap.add_argument("--siblings", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 13, 27])
    ap.add_argument("--step-index", type=int, default=2, help="which recorded decode step (0,32,64,127 -> 0..3)")
    ap.add_argument("--collectives", nargs="+", choices=COLLECTIVES, default=list(COLLECTIVES))
    ap.add_argument("--q-heads", type=int, default=28)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--tol", type=float, default=2e-2, help="max |merged - unsharded| allowed (bf16)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fused-merge", action="store_true",
                    help="allgather merge with the fused Triton LSE kernel (CPU: merge_many)")
    ap.add_argument("--cuda-graphs", action="store_true",
                    help="capture local attention and the merge in CUDA graphs (communication stays eager)")
    ap.add_argument("--graph-union", choices=["compact", "dense"], default="compact",
                    help="with --cuda-graphs: union_decode plan built before capture (compact) or inside it (dense)")
    ap.add_argument("--select", choices=["none", "pages"], default="none",
                    help="pages: also time sharded page selection (fused page-score kernel + exact global top-m)")
    ap.add_argument("--index-heads", type=int, default=16, help="indexer heads (--select pages)")
    ap.add_argument("--index-dim", type=int, default=64, help="indexer dim (--select pages)")
    ap.add_argument("--method", choices=METHODS, default="sibyl",
                    help="local attention: sibyl = Triton union_decode, own pages (default); sibyl_fi_union = "
                         "FlashInfer shared-prefix kernel over the shard's union pages (union attend)")
    ap.add_argument("--kv-dtype", choices=list(KV_DTYPES), nargs="+", default=["bf16"],
                    help="prefix KV storage for --method sibyl_fi_union (kv_fp8.to_fp8_paged on each shard); the "
                         "unsharded reference uses the same storage. Several values: the whole grid once per value")
    ap.add_argument("--fp8-tol", type=float, default=5e-2,
                    help="max |fp8 unsharded - bf16 unsharded| allowed (fp8_err column)")
    ap.add_argument("--cpu", action="store_true", help="force gloo + reference attention even if CUDA exists")
    ap.add_argument("--out", default=None)
    add_synth_args(ap)
    a = ap.parse_args(argv)
    a.kv_dtypes = list(dict.fromkeys(a.kv_dtype))
    a.kv_dtype = a.kv_dtypes[0]
    if a.method == "sibyl" and a.kv_dtypes != ["bf16"]:
        ap.error("--kv-dtype fp8/fp8_token_head needs --method sibyl_fi_union (Triton union_decode is bf16 only)")
    try:
        overlap_modes(a)
    except ValueError as e:
        ap.error(str(e))
    return a


def main(argv=None):
    a = parse_args(argv)
    cuda = torch.cuda.is_available() and not a.cpu
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    owns_pg = not dist.is_initialized()
    if owns_pg:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        return _run(a, cuda)
    finally:
        if owns_pg:
            dist.destroy_process_group()


def _run(a, cuda):
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    gpu = torch.cuda.get_device_name().replace(" ", "_") if cuda else "cpu"
    hq, hkv, d = a.q_heads, a.kv_heads, a.head_dim
    scale = 1.0 / math.sqrt(d)
    use_graphs = a.cuda_graphs and cuda
    graphs_req = "no" if not a.cuda_graphs else ("cpu-eager" if not cuda else None)
    select = a.select == "pages"
    fi_union = a.method == "sibyl_fi_union"
    attn_impl = ("flashinfer" if fi_union else "triton") if cuda else "reference"
    modes = overlap_modes(a)
    rows = []
    for kv_dtype in a.kv_dtypes:
        for src in iter_sources(a):
            setting, P, page, topk, num_pages = src.setting, src.prefix_len, src.page, src.topk, src.num_pages
            if num_pages < world:
                raise ValueError(f"{setting}: {num_pages} pages cannot be split over {world} ranks")
            bounds = shard_bounds(num_pages, world)              # page units, so shards are page-aligned
            plo, phi = bounds[rank]
            # same seed on every rank -> identical synthetic K/V and queries; each rank keeps only its shard
            g = torch.Generator(device=dev).manual_seed(a.seed)
            K = torch.randn(hkv, P, d, device=dev, generator=g).bfloat16()
            V = torch.randn(hkv, P, d, device=dev, generator=g).bfloat16()
            full = PagedPrefix.from_dense(K, V, page)
            del K, V
            local = shard_prefix(full, plo, phi)
            tscales = fp8_tensor_scales(full) if fi_union and kv_dtype == "fp8" else None   # whole-prefix scales
            attend_local = make_attend(local, cuda, scale) if not fi_union else None
            attend_full = make_attend(full, cuda, scale) if rank == 0 and not fi_union else None
            if rank != 0:
                full = None
            if select:
                # separate generator: the default run's K/V/q stream is unchanged
                gi = torch.Generator(device=dev).manual_seed(a.seed + 1)
                ki = torch.randn(P, a.index_dim, device=dev, generator=gi).bfloat16()
                ki_local = ki[plo * page: min(phi * page, P)].contiguous()
                ki_full = ki if rank == 0 else None
                del ki
                page_scores = make_page_scores(cuda, page)
            for n in a.siblings:
                if src.max_siblings is not None and n > src.max_siblings and all(uf is None for _, uf in modes):
                    if rank == 0:
                        print(f"skip {setting} n={n}: recording has only {src.max_siblings} siblings", flush=True)
                    continue
                q = torch.randn(n, hq, d, device=dev, generator=g).bfloat16()
                ua_local = ua_full = ua_ref = local_fn = full_fn = None        # free the previous n's first
                if fi_union:
                    ua_local = UnionAttend(local, n, hq, scale, kv_dtype, cuda, tscales)
                    if rank == 0:
                        ua_full = UnionAttend(full, n, hq, scale, kv_dtype, cuda, tscales)
                        if kv_dtype != "bf16":                  # bf16 reference for fp8_err
                            ua_ref = UnionAttend(full, n, hq, scale, "bf16", cuda)
                if select:
                    qi = torch.randn(n, a.index_heads, a.index_dim, device=dev, generator=gi).bfloat16()
                    wi = torch.randn(n, a.index_heads, device=dev, generator=gi)
                for layer, mode in itertools.product(a.layers, modes):
                    got = selection(src, n, layer, a.step_index, mode, a.seed)
                    if got is None:                                  # recording has fewer than n siblings
                        continue
                    sel, uf_req = got[0].to(dev), got[1]
                    sel_local = sel[:, plo:phi].contiguous()
                    union_per = [int(sel[:, lo:hi].any(0).sum()) for lo, hi in bounds]
                    selected_per = [int(sel[:, lo:hi].sum()) for lo, hi in bounds]
                    mean_union = sum(union_per) / world
                    common = dict(
                        gpu=gpu, world=world, backend=dist.get_backend(), setting=setting, page=page, topk=topk,
                        prefix_len=P, siblings=n, layer=layer, step_index=a.step_index, num_pages=num_pages,
                        shard_pages="/".join(str(hi - lo) for lo, hi in bounds),
                        union_pages=int(sel.any(0).sum()),
                        union_pages_per_shard="/".join(map(str, union_per)),
                        selected_pages_per_shard="/".join(map(str, selected_per)),
                        imbalance=round(max(union_per) / mean_union, 4) if mean_union else 1.0,
                        payload_bytes=n * hq * (d + 1) * 4,
                    )

                    # attention callables: eager (default, plan built inside union_decode) or CUDA-graph replay
                    def with_plan(attend, s):
                        if not use_graphs:
                            return lambda: attend(q, s)
                        if a.graph_union == "compact":
                            plan = union_plan(s, "own")                  # host sync, outside the capture
                            return lambda: attend(q, s, plan)
                        return lambda: attend(q, s, union_plan(s, "own", compact=False))

                    status = []
                    plan_ms = unsharded_plan_ms = float("nan")
                    if fi_union:
                        # FlashInfer plan() is host-side: once per (setting, n, layer), before capture and timing
                        plan_ms = ua_local.plan(sel_local)
                        local_call = (lambda ua=ua_local: ua(q))
                    else:
                        local_call = with_plan(attend_local, sel_local)
                    local_fn, st = prepare(local_call, use_graphs, "local")
                    status.append(st)

                    sel_cols = dict(select_ms="", select_comm_ms="", unsharded_select_ms="", select_match="",
                                    e2e_speedup="")
                    sel_times = (0.0, 0.0)
                    unsharded_select_ms = float("nan")
                    if select:
                        budget = sel.sum(1)                              # recorded pages per sibling (global)
                        max_budget = int(budget.max())
                        kmax = max(1, max_budget)

                        def select_local_raw():
                            ps = page_scores(qi, wi, ki_local)           # [n, local pages]
                            kk = min(kmax, ps.shape[1])
                            vals = ps.topk(kk, 1).values
                            if kk < kmax:
                                vals = torch.nn.functional.pad(vals, (0, kmax - kk), value=float("-inf"))
                            return ps, vals

                        select_local, st = prepare(select_local_raw, use_graphs, "select")
                        status.append(st)

                        def select_exchange(ps, vals):
                            top = _all_gather_cat(vals).topk(kmax, 1).values     # global best kmax per sibling
                            thr = top.gather(1, (budget.clamp_min(1) - 1)[:, None])
                            return (ps >= thr) & (budget > 0)[:, None]

                        def select_step(m):
                            m.mark()
                            ps, vals = select_local()
                            m.mark()
                            out = select_exchange(ps, vals)
                            m.mark()
                            return out

                        mine = select_step(_NoMarks())
                        sel_parts = [None] * world
                        dist.all_gather_object(sel_parts, mine.cpu())
                        sel_times = tuple(timed_steps(select_step, cuda, a.warmup, a.iters)[:2])
                        sel_ranks = [None] * world
                        dist.all_gather_object(sel_ranks, sel_times)
                        if rank == 0:
                            def select_full_raw():
                                return topk_pages(page_scores(qi, wi, ki_full), budget, max_budget=max_budget)

                            select_full, _ = prepare(select_full_raw, use_graphs, "unsharded select")
                            ref_sel = select_full_raw().cpu()
                            match = float((torch.cat(sel_parts, 1) == ref_sel).float().mean())

                            def unsharded_select(m):
                                m.mark()
                                select_full()
                                m.mark()

                            unsharded_select_ms = timed_steps(unsharded_select, cuda, a.warmup, a.iters,
                                                              barrier=False)[-1]
                            sel_cols.update(select_ms=round(max(t[0] for t in sel_ranks), 4),
                                            select_comm_ms=round(max(t[1] for t in sel_ranks), 4),
                                            unsharded_select_ms=round(unsharded_select_ms, 4),
                                            select_match=f"{match:.4f}")
                        dist.barrier()

                    ref_out = ref_lse = None
                    unsharded_ms = fp8_err = float("nan")
                    if rank == 0:
                        if fi_union:
                            unsharded_plan_ms = ua_full.plan(sel)
                            ref_out, ref_lse = ua_full(q)
                            full_call = (lambda ua=ua_full: ua(q))
                            if ua_ref is not None:
                                ua_ref.plan(sel, reps=1)
                                fp8_err = _max_err(ref_out, ua_ref(q)[0])
                                assert fp8_err <= a.fp8_tol, (f"{kv_dtype} vs bf16 unsharded union mismatch "
                                                              f"{fp8_err:.3e} ({setting}, n={n}, layer {layer})")
                        else:
                            ref_out, ref_lse = attend_full(q, sel)
                            full_call = with_plan(attend_full, sel)
                        ref_out, ref_lse = ref_out.clone(), ref_lse.clone()
                        full_fn, _ = prepare(full_call, use_graphs, "unsharded")

                        def unsharded(m):
                            m.mark()
                            full_fn()
                            m.mark()

                        unsharded_ms = timed_steps(unsharded, cuda, a.warmup, a.iters, barrier=False)[-1]
                    dist.barrier()

                    for coll in a.collectives:
                        merge_fn = gbuf = None
                        coll_status = list(status)
                        if coll == "allgather" and use_graphs:
                            # fixed receive buffer -> the merge graph reads views of it
                            gbuf = torch.zeros(world, n, hq, d + 1, device=dev)
                            outs_v, lses_v = gbuf[..., :-1], gbuf[..., -1]
                            merge_fn, st = prepare(lambda: merge_partials(outs_v, lses_v, fused=a.fused_merge),
                                                   True, "merge")
                            coll_status.append(st)

                        def step(m, coll=coll, merge_fn=merge_fn, gbuf=gbuf):
                            m.mark()
                            o, l = local_fn()
                            m.mark()
                            if coll == "allgather":
                                outs, lses = gather_partials(o, l, buf=gbuf)
                                m.mark()
                                out, lse = merge_fn() if merge_fn else merge_partials(outs, lses, fused=a.fused_merge)
                                m.mark()
                                return out, lse, slice(0, n)
                            out, lse, sl = lse_reduce_scatter(o, l)
                            m.mark()
                            m.mark()                            # merge is fused into the collective
                            return out, lse, sl

                        out, lse, sl = step(_NoMarks())
                        # correctness (outside timing): collect every rank's owned siblings on rank 0
                        if coll == "allgather":
                            got_out, got_lse = out.clone(), lse.clone()      # graph outputs are reused buffers
                        else:
                            parts = [None] * world
                            dist.all_gather_object(parts, (sl.start, out.cpu(), lse.cpu()))
                            parts.sort(key=lambda t: t[0])
                            got_out = torch.cat([p[1] for p in parts])
                            got_lse = torch.cat([p[2] for p in parts])
                        local_ms, comm_ms, merge_ms, total_ms = timed_steps(step, cuda, a.warmup, a.iters)
                        per_rank = [None] * world
                        dist.all_gather_object(per_rank, (local_ms, comm_ms, merge_ms, total_ms, coll_status,
                                                          sum(sel_times), plan_ms))
                        if rank != 0:
                            continue
                        err = _max_err(got_out, ref_out)
                        lse_err = _lse_err(got_lse, ref_lse)
                        assert err <= a.tol, (f"sharded vs unsharded mismatch {err:.3e} "
                                              f"({setting}, n={n}, layer {layer}, {coll})")
                        total = max(t[3] for t in per_rank)
                        all_status = [s for t in per_rank for s in t[4]]
                        graphs = graphs_req or ("eager-fallback" if "eager-fallback" in all_status else "yes")
                        if not a.fused_merge:
                            fused = "no"
                        else:
                            fused = "n/a" if coll != "allgather" else ("yes" if cuda else "cpu-fallback")
                        row_sel = dict(sel_cols)
                        if select:
                            e2e = max(t[3] + t[5] for t in per_rank)
                            row_sel["e2e_speedup"] = round((unsharded_select_ms + unsharded_ms) / e2e, 3) \
                                if e2e > 0 else float("nan")
                        rows.append(dict(
                            common, method=a.method, kv_dtype=kv_dtype, attn_impl=attn_impl, collective=coll,
                            local_ms=round(local_ms, 4), local_ms_max=round(max(t[0] for t in per_rank), 4),
                            local_ms_per_rank="/".join(f"{t[0]:.4f}" for t in per_rank),
                            comm_ms=round(comm_ms, 4), merge_ms=round(merge_ms, 4), total_ms=round(total, 4),
                            total_ms_per_rank="/".join(f"{t[3]:.4f}" for t in per_rank),
                            unsharded_ms=round(unsharded_ms, 4),
                            speedup=round(unsharded_ms / total, 3) if total > 0 else float("nan"),
                            max_err=f"{err:.2e}", max_lse_err=f"{lse_err:.2e}",
                            fused_merge=fused, graphs=graphs,
                            graph_union=("n/a" if fi_union else a.graph_union) if a.cuda_graphs else "",
                            # FlashInfer plan (host wall-clock ms, outside timing): max over ranks; unsharded on rank 0
                            plan_ms=round(max(t[6] for t in per_rank), 4) if fi_union else "",
                            unsharded_plan_ms=round(unsharded_plan_ms, 4) if fi_union else "",
                            fp8_err=f"{fp8_err:.2e}" if fi_union and kv_dtype != "bf16" else "",
                            select=a.select, **row_sel,
                            # crossover-grid columns (shared with bench_kernels): attn_ms = local + merge, step_ms =
                            # the whole step incl. selection (select + select_comm + total), both max over ranks
                            overlap_mode=mode[0], union_factor=round(union_factor(sel), 4),
                            union_factor_req=uf_req if uf_req is not None else "",
                            pages_per_sibling=round(float(sel.sum(1).float().mean()), 1),
                            attn_ms=round(max(t[0] + t[2] for t in per_rank), 4),
                            step_ms=round(max(t[3] + t[5] for t in per_rank), 4),
                        ))
                        print(f"{setting:22s} n={n:<2} L{layer:<2} {mode[0]:8s} {a.method}/{kv_dtype} {coll:14s} local {local_ms:7.3f} comm {comm_ms:7.3f}"
                              f" merge {merge_ms:6.3f} total {total:7.3f} | unsharded {unsharded_ms:7.3f}"
                              f"  x{unsharded_ms / total if total else float('nan'):5.2f}"
                              f"  union/shard {common['union_pages_per_shard']}  err {err:.1e}"
                              f"  fused={fused} graphs={graphs}"
                              + (f"  select {row_sel['select_ms']}+{row_sel['select_comm_ms']}"
                                 f" vs {row_sel['unsharded_select_ms']} match {row_sel['select_match']}"
                                 f" e2e x{row_sel['e2e_speedup']}" if select else ""), flush=True)
    if rank != 0:
        return None
    out = pathlib.Path(a.out or f"results/bench_sharded/{gpu}_{world}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit("no rows: check --siblings/--layers against the recording")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)
    return str(out)


if __name__ == "__main__":
    main()
