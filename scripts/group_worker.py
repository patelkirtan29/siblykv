"""Option A, Task L1: one sibling group's decode loop, live, on the GPUs the placement scheduler gave it.

  [torchrun --nproc_per_node d --master_port P] scripts/group_worker.py --name G --prefix-len L --siblings n \
      --union-factor u --kv-dtype bf16|fp8_token_head --steps S --layers 28 --page 64 --budget-frac 0.03125 \
      --reserve-gib 14.2 --seed s --out <path>.json

World 1 without torchrun. Every rank holds a contiguous, page-aligned shard of a synthetic prefix (Qwen2.5-7B-1M
shapes: 28 q heads, 4 KV heads, head dim 128; indexer 16 heads x 64) for ALL --layers, stored in --kv-dtype
(fp8_token_head keeps only the fp8 pages and their per-(token, head) scales), plus the shard's bf16 indexer keys
per layer, plus a --reserve-gib dummy "weights" tensor allocated last. So a placement that would not fit really runs
out of memory: OOM anywhere in setup -> ok=false with the error, exit 0 (every rank agrees before the first timed
collective, so one rank's OOM does not hang the others). Other failures -> ok=false, exit 1.

One decode step = for every layer, the path of scripts/bench_sharded.py --method sibyl_fi_union --select pages
--fused-merge --cuda-graphs (bench_kernels.py's sibyl_fi_union for world 1), reusing its code:
  select   fused indexer page scores over the rank's shard (kernels.indexer.batched_index_page_scores) and its top
           pages; world > 1: all-gather of the shards' top scores and the global m-th score threshold (exact global
           top-m, bench_sharded's select_exchange); world 1: select.topk_pages over the whole prefix
  attend   bench_sharded.UnionAttend: FlashInfer's shared-prefix kernel over the shard's union pages
  merge    world > 1: sharded.gather_partials (one all-gather of the packed (out, lse)) + merge_partials (fused LSE
           kernel unless --no-fused-merge)
Selections are synthetic (synth_select.selection: exactly round(budget-frac * pages) pages per sibling, union factor
--union-factor), one fixed selection per layer reused every step, as the benches do; FlashInfer plans are built once
per layer before timing, so a step times kernels and collectives, not Python RNG or host planning. The attended
pages are those fixed selections; the timed selection's result is computed and discarded (as in the benches).

CUDA graphs (default; --no-cuda-graphs to disable): world 1 captures select + attend of a layer in one graph per
layer; world > 1 captures the shard's select and attend per layer and one shared merge graph; collectives stay eager
between replays (bench_sharded.prepare). One FlashInfer float workspace (--workspace-mb) serves every layer; each
layer's plan keeps FlashInfer's own 8 MiB int buffer. A step ends with a device synchronize (the sampled token is
needed on the host); its time is CUDA events start..end on each rank, the reported step_ms is the max over ranks;
comm_ms is the time inside the two collectives per layer, summed over layers (max over ranks).

CPU (--cpu or no CUDA): gloo + reference attention (masked_attention over the dequantized shard), same selections
and merge, for tests; --mem-cap-gib then emulates the device: a resident allocation past the cap raises OOM.
On GPU --mem-cap-gib caps this process with torch.cuda.set_per_process_memory_fraction (e.g. an A5000 on an H100).

JSON (rank 0 writes --out): name, prefix_len, siblings, union_factor (requested), kv_dtype, world, steps, layers,
step_ms [per timed step, max over ranks], mean_ms, p50_ms, p95_ms, comm_ms_mean, peak_gib (max over ranks; GPU:
torch peak allocated during the timed steps, i.e. resident + step temporaries; CPU: resident bytes), setup_s
(process start -> first timed step: allocation, plans, graph capture, warm-up steps), wall_s (process start -> end
of the timed steps, so setup INCLUDED; wall_s - setup_s is the timed-step wall, ~ sum(step_ms) plus host gaps;
interpreter/torch import before main() and teardown after are outside both), start_ts, end_ts (epoch s, same span),
host, gpus (CUDA_VISIBLE_DEVICES), ok, error; plus oom, overlap_mode, union_factor_achieved, union_pages_mean,
budget_pages, num_pages, page, reserve_gib, resident_gib, setup_peak_gib, peak_reserved_gib, plan_ms_mean, graphs,
fused_merge, gpu_name, steps_s, warmup.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import pathlib
import socket
import sys
import time
import traceback

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import bench_sharded as bs  # noqa: E402  (UnionAttend, shard_prefix, prepare, make_page_scores, _all_gather_cat)
from sibylkv.kv_fp8 import to_fp8_paged  # noqa: E402
from sibylkv.paged import PagedPrefix  # noqa: E402
from sibylkv.select import topk_pages  # noqa: E402
from sibylkv.sharded import gather_partials, merge_partials, shard_bounds  # noqa: E402
from sibylkv.synth_select import OVERLAP_LEVELS, Source, budget_pages, selection, union_factor  # noqa: E402

GIB = 2 ** 30
WORKER_KV_DTYPES = ("bf16", "fp8_token_head")


# ---------------------------------------------------------------- memory accounting
def resident_bytes(prefix_len, world, rank, kv_dtype, page=64, layers=28, hkv=4, head_dim=128, index_dim=64):
    """Bytes this rank keeps resident for the prefix, all layers: {kv (K + V pages, last page padded), scales
    (fp8_token_head: fp32 per token and KV head, K and V), index (bf16 indexer keys of the shard's tokens)}.
    The --reserve-gib tensor, FlashInfer buffers and step temporaries are not included."""
    if kv_dtype not in WORKER_KV_DTYPES:
        raise ValueError(f"kv_dtype must be one of {WORKER_KV_DTYPES}, got {kv_dtype!r}")
    num_pages = -(-prefix_len // page)
    plo, phi = shard_bounds(num_pages, world)[rank]
    slots = (phi - plo) * page * hkv
    tokens = min(phi * page, prefix_len) - plo * page
    return dict(kv=layers * 2 * slots * head_dim * (2 if kv_dtype == "bf16" else 1),
                scales=layers * 2 * slots * 4 if kv_dtype == "fp8_token_head" else 0,
                index=layers * tokens * index_dim * 2)


class _Budget:
    """CPU emulation of a device with --mem-cap-gib: charge() before each resident allocation, OOM past the cap.
    On GPU the cap is the allocator's (set_per_process_memory_fraction) and charge() only counts."""

    def __init__(self, cap_bytes, enforce):
        self.cap, self.enforce, self.used = cap_bytes, enforce, 0

    def charge(self, nbytes, what):
        if self.enforce and self.cap is not None and self.used + nbytes > self.cap:
            raise torch.OutOfMemoryError(
                f"out of memory (emulated cap {self.cap / GIB:.4g} GiB): {what} needs {nbytes / GIB:.4g} GiB, "
                f"{self.used / GIB:.4g} GiB already resident")
        self.used += nbytes


def _is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


# ---------------------------------------------------------------- CLI
def _union_factor_arg(s):
    if s in OVERLAP_LEVELS:
        return s, OVERLAP_LEVELS[s]
    try:
        x = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or one of {list(OVERLAP_LEVELS)}, got {s!r}") from None
    if x < 1:
        raise argparse.ArgumentTypeError(f"union factor must be >= 1, got {x}")
    return f"uf{x:g}", x


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--prefix-len", type=int, required=True)
    ap.add_argument("--siblings", type=int, required=True)
    ap.add_argument("--union-factor", type=_union_factor_arg, required=True,
                    help=f"union factor u (>= 1, clamped to n) or a level {OVERLAP_LEVELS}")
    ap.add_argument("--kv-dtype", choices=WORKER_KV_DTYPES, default="bf16")
    ap.add_argument("--steps", type=int, default=512, help="timed decode steps")
    ap.add_argument("--warmup", type=int, default=3, help="untimed decode steps first")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--page", type=int, default=64)
    ap.add_argument("--budget-frac", type=float, default=1 / 32)
    ap.add_argument("--reserve-gib", type=float, default=14.2, help="dummy model-weights tensor per rank")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q-heads", type=int, default=28)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--index-heads", type=int, default=16)
    ap.add_argument("--index-dim", type=int, default=64)
    ap.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false")
    ap.add_argument("--no-fused-merge", dest="fused_merge", action="store_false")
    ap.add_argument("--workspace-mb", type=int, default=256, help="FlashInfer float workspace, shared by all layers")
    ap.add_argument("--mem-cap-gib", type=float, default=None,
                    help="cap this process's device memory (GPU: allocator fraction; CPU: emulated)")
    ap.add_argument("--timeout-s", type=int, default=600, help="process-group timeout (world > 1)")
    ap.add_argument("--cpu", action="store_true", help="gloo + reference attention even if CUDA exists")
    ap.add_argument("--dump-out", default=None,
                    help="rank 0 saves the last step's per-layer [(out, lse)] here (torch.save; tests)")
    ap.add_argument("--simulate-oom-rank", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.overlap_mode, a.union_factor = a.union_factor
    for k in ("prefix_len", "siblings", "steps", "layers", "page"):
        if getattr(a, k) < 1:
            ap.error(f"--{k.replace('_', '-')} must be >= 1")
    return a


# ---------------------------------------------------------------- one group on one rank
class _Clock:
    def __init__(self, cuda):
        self.cuda = cuda

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b - a) * 1e3

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


class _Layer:
    pass


class GroupRank:
    """This rank's resident state (shard KV for every layer, indexer keys, plans, graphs, reserve) and its step."""

    def __init__(self, a, rank, world, dev, cuda):
        self.a, self.rank, self.world, self.dev, self.cuda = a, rank, world, dev, cuda
        self.layers, self.reserve, self.ws, self.gbuf, self.merge_fn = [], None, None, None, None
        self.status, self.plan_ms, self.union_pages, self.ufs = [], [], [], []
        self.budget = _Budget(None if a.mem_cap_gib is None else int(a.mem_cap_gib * GIB), enforce=not cuda)
        self.setup_peak = 0.0
        self.resident_expected = sum(resident_bytes(a.prefix_len, world, rank, a.kv_dtype, a.page, a.layers,
                                                    a.kv_heads, a.head_dim, a.index_dim).values())
        self.resident_measured = self.allocated_before_reserve = None

    def release(self):
        self.layers, self.reserve, self.ws, self.gbuf, self.merge_fn = [], None, None, None, None
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()

    def peak_gib(self):
        if self.cuda:
            return torch.cuda.max_memory_allocated() / GIB
        return self.budget.used / GIB

    def setup(self):
        a, rank, world, dev, cuda = self.a, self.rank, self.world, self.dev, self.cuda
        if cuda and a.mem_cap_gib is not None:
            total = torch.cuda.get_device_properties(dev).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_gib * GIB / total), dev)
        P, page, n = a.prefix_len, a.page, a.siblings
        hq, hkv, d = a.q_heads, a.kv_heads, a.head_dim
        self.num_pages = num_pages = -(-P // page)
        if num_pages < world:
            raise ValueError(f"{num_pages} pages cannot be split over {world} ranks")
        plo, phi = shard_bounds(num_pages, world)[rank]
        tlo, thi = plo * page, min(phi * page, P)
        self.budget_pages = b = budget_pages(num_pages, a.budget_frac)
        src = Source(f"synth_P{P}_b{page}", P, page, b * page, num_pages, b, None)
        mode = (a.overlap_mode, a.union_factor)
        per_layer = {k: v // a.layers for k, v in resident_bytes(P, world, rank, a.kv_dtype, page, a.layers, hkv, d,
                                                                 a.index_dim).items()}
        scale = 1.0 / math.sqrt(d)
        bf16 = dict(device=dev, dtype=torch.bfloat16)
        if cuda:
            self.ws = torch.empty(a.workspace_mb << 20, dtype=torch.uint8, device=dev)
        page_scores = bs.make_page_scores(cuda, page)
        use_graphs = a.cuda_graphs and cuda
        for li in range(a.layers):
            if a.simulate_oom_rank == rank and li == 1:
                raise torch.OutOfMemoryError("out of memory (simulated)")
            self.budget.charge(per_layer["kv"] + per_layer["scales"], f"layer {li} prefix KV")
            # same seed on every rank: the whole layer is drawn, this rank keeps its shard (exact vs world 1)
            g = torch.Generator(device=dev).manual_seed(a.seed * 1_000_003 + li)
            full = PagedPrefix(torch.randn(num_pages, page, hkv, d, generator=g, **bf16),
                               torch.randn(num_pages, page, hkv, d, generator=g, **bf16), page, P)
            full.k.view(-1, hkv, d)[P:] = 0
            full.v.view(-1, hkv, d)[P:] = 0
            local = bs.shard_prefix(full, plo, phi)
            del full
            ua = bs.UnionAttend(local, n, hq, scale, a.kv_dtype, cuda)
            if cuda:      # one shared workspace; keep only the kv_dtype pages (drop the bf16 shard for fp8)
                ua.fi.ws = self.ws
                ua.fi.prefix = PagedPrefix(ua.fi.kv_prefix.k, ua.fi.kv_prefix.v, local.page, local.length)
                store = [ua.fi.kv_prefix.k, ua.fi.kv_prefix.v, *ua.fi.run_scales.get("kv_cache_sf", ())]
            elif a.kv_dtype == "bf16":   # CPU: the reference path keeps fp32 copies; hold the real storage too
                store = [local.k, local.v]
            else:
                store = list(to_fp8_paged(local, granularity="token_head"))
                store = [store[0].k, store[0].v, store[1], store[2]]
            del local
            self.budget.charge(per_layer["index"], f"layer {li} indexer keys")
            ki = torch.randn(P, a.index_dim, generator=g, **bf16)[tlo:thi].clone()   # clone: own storage only
            L = _Layer()
            L.ua, L.ki = ua, ki
            L.store = store
            L.q = torch.randn(n, hq, d, generator=g, **bf16)
            L.qi = torch.randn(n, a.index_heads, a.index_dim, generator=g, **bf16)
            L.wi = torch.randn(n, a.index_heads, generator=g, device=dev)
            sel, _ = selection(src, n, li, 0, mode, a.seed)
            self.union_pages.append(int(sel.any(0).sum()))
            self.ufs.append(union_factor(sel))
            self.plan_ms.append(ua.plan(sel[:, plo:phi].contiguous().to(dev), reps=1))
            L.fn = L.sel_fn = L.attn_fn = None
            if world == 1:
                def layer_step(L=L):
                    s = topk_pages(page_scores(L.qi, L.wi, L.ki), b)
                    o, lse = L.ua(L.q)
                    return s, o, lse
                L.raw = layer_step
            else:
                def select_local(L=L):
                    ps = page_scores(L.qi, L.wi, L.ki)              # [n, shard pages]
                    kk = min(b, ps.shape[1])
                    vals = ps.topk(kk, 1).values
                    if kk < b:
                        vals = torch.nn.functional.pad(vals, (0, b - kk), value=float("-inf"))
                    return ps, vals
                L.raw_sel, L.raw_attn = select_local, (lambda L=L: L.ua(L.q))
            self.layers.append(L)
        if world > 1:
            self.gbuf = torch.zeros(world, n, hq, d + 1, device=dev)
        # what this rank really holds: unique storages of its shard KV, scales and indexer keys (a view that kept a
        # whole-prefix base alive shows up here as the base's size)
        storages = {}
        for L in self.layers:
            for t in [*L.store, L.ki]:
                st = t.untyped_storage()
                storages[st.data_ptr()] = st.nbytes()
        self.resident_measured = sum(storages.values())
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()             # construction temporaries go back before the weights arrive
            self.allocated_before_reserve = torch.cuda.memory_allocated()
        reserve = int(a.reserve_gib * GIB)
        self.budget.charge(reserve, f"--reserve-gib {a.reserve_gib} (model weights reserve)")
        self.reserve = torch.empty(reserve, dtype=torch.uint8, device=dev)
        if cuda:
            self.reserve.fill_(0)                # touch it
        # graphs last: they run in the memory that is left, as a real engine's would
        for li, L in enumerate(self.layers):
            if world == 1:
                L.fn, st = bs.prepare(L.raw, use_graphs, f"layer {li}")
                self.status.append(st)
            else:
                L.sel_fn, st1 = bs.prepare(L.raw_sel, use_graphs, f"layer {li} select")
                L.attn_fn, st2 = bs.prepare(L.raw_attn, use_graphs, f"layer {li} attend")
                self.status += [st1, st2]
        if world > 1:
            outs_v, lses_v = self.gbuf[..., :-1], self.gbuf[..., -1]
            self.merge_fn, st = bs.prepare(lambda: merge_partials(outs_v, lses_v, fused=a.fused_merge),
                                           use_graphs, "merge")
            self.status.append(st)
        if cuda:
            torch.cuda.synchronize()
            self.setup_peak = torch.cuda.max_memory_allocated() / GIB
            torch.cuda.reset_peak_memory_stats()
        else:
            self.setup_peak = self.budget.used / GIB

    def step(self, clock, collect=None):
        """One decode step over all layers -> (step ms, comm ms) on this rank."""
        b, comm = self.budget_pages, []
        t0 = clock.mark()
        for L in self.layers:
            if self.world == 1:
                _, o, lse = L.fn()
            else:
                ps, vals = L.sel_fn()
                c0 = clock.mark()
                top = bs._all_gather_cat(vals).topk(b, 1).values      # global top-b scores per sibling
                _ = ps >= top[:, b - 1:b]                              # this shard's pages of the global top-b
                c1 = clock.mark()
                o, lse = L.attn_fn()
                c2 = clock.mark()
                gather_partials(o, lse, buf=self.gbuf)
                c3 = clock.mark()
                o, lse = self.merge_fn()
                comm += [(c0, c1), (c2, c3)]
            if collect is not None:
                collect.append((o.float().cpu().clone(), lse.float().cpu().clone()))
        t1 = clock.mark()
        clock.sync()
        return clock.ms(t0, t1), sum(clock.ms(x, y) for x, y in comm)


# ---------------------------------------------------------------- driver
def _gather(obj, world):
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def _mem(g):
    return dict(rexp=g.resident_expected, rmeas=g.resident_measured, alloc=g.allocated_before_reserve)


def _mem_fields(states):
    """Max over ranks: resident_expected_gib (resident_bytes: shard KV + scales + indexer keys), resident_measured_gib
    (unique storages this rank actually holds for those), allocated_before_reserve_gib (GPU: torch allocated after
    construction, i.e. resident + FlashInfer workspace/int buffers + merge buffer), each None if not reached."""
    def mx(k):
        vals = [s[k] for s in states if s[k] is not None]
        return round(max(vals) / GIB, 6) if vals else None
    return dict(resident_expected_gib=mx("rexp"), resident_measured_gib=mx("rmeas"),
                allocated_before_reserve_gib=mx("alloc"))


def _percentile(xs, p):
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _write_json(path, rec):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def main(argv=None):
    start_ts, p0 = time.time(), time.perf_counter()
    a = parse_args(argv)
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    cuda = torch.cuda.is_available() and not a.cpu
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    owns_pg = world > 1 and not dist.is_initialized()
    if owns_pg:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(seconds=a.timeout_s))
    try:
        return _run(a, rank, world, cuda, start_ts, p0)
    finally:
        if owns_pg:
            dist.destroy_process_group()


def _run(a, rank, world, cuda, start_ts, p0):
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    rec = dict(name=a.name, prefix_len=a.prefix_len, siblings=a.siblings, union_factor=a.union_factor,
               kv_dtype=a.kv_dtype, world=world, steps=a.steps, layers=a.layers, step_ms=[], mean_ms=None,
               p50_ms=None, p95_ms=None, comm_ms_mean=None, peak_gib=None, setup_s=None, wall_s=None,
               start_ts=start_ts, end_ts=None, host=socket.gethostname(),
               gpus=os.environ.get("CUDA_VISIBLE_DEVICES", ""), ok=False, error=None, oom=False,
               overlap_mode=a.overlap_mode, page=a.page, reserve_gib=a.reserve_gib, warmup=a.warmup,
               gpu_name=torch.cuda.get_device_name(dev) if cuda else "cpu")
    if world > 1:
        dist.barrier()                           # communicator up before memory fills, so failures can be agreed on
    g = GroupRank(a, rank, world, dev, cuda)
    err, oom, peak = None, False, 0.0
    try:
        g.setup()
    except Exception as e:  # noqa: BLE001 - reported in the JSON
        err, oom, peak = f"rank {rank}: {type(e).__name__}: {e}", _is_oom(e), g.peak_gib()
        if not oom:
            traceback.print_exc()
    if err is not None:
        g.release()                              # outside the except: the traceback no longer pins the tensors
    states = _gather(dict(err=err, oom=oom, peak=peak, **_mem(g)), world)
    failed = [s for s in states if s["err"] is not None]
    if failed:
        g.release()
        oom_all = all(s["oom"] for s in failed)
        rec.update(_mem_fields(states))
        rec.update(error="; ".join(s["err"] for s in failed), oom=oom_all,
                   peak_gib=round(max(s["peak"] for s in states), 6), end_ts=time.time(),
                   wall_s=round(time.perf_counter() - p0, 3))
        if rank == 0:
            _write_json(a.out, rec)
        return 0 if oom_all else 1

    clock = _Clock(cuda)
    steps, comms, dump = [], [], None
    try:
        for _ in range(a.warmup):
            g.step(clock)
        setup_s = time.perf_counter() - p0
        t_loop = time.perf_counter()
        for _ in range(a.steps):
            s, c = g.step(clock)
            steps.append(s)
            comms.append(c)
        steps_s = time.perf_counter() - t_loop
        end_ts, wall_s = time.time(), time.perf_counter() - p0
        if a.dump_out:
            dump = []
            g.step(clock, collect=dump)
        err, oom = None, False
    except Exception as e:  # noqa: BLE001 - peers may be stuck in a collective until --timeout-s
        err, oom = f"rank {rank}: {type(e).__name__}: {e}", _is_oom(e)
        traceback.print_exc()
    mine = dict(err=err, oom=oom, steps=steps, comms=comms, peak=g.peak_gib(), setup_peak=g.setup_peak,
                reserved=(torch.cuda.max_memory_reserved() / GIB) if cuda else g.budget.used / GIB,
                resident=g.budget.used / GIB, status=g.status, **_mem(g))
    states = _gather(mine, world)
    g.release()
    if rank != 0:
        return 0 if all(s["err"] is None or s["oom"] for s in states) else 1
    failed = [s for s in states if s["err"] is not None]
    rec.update(peak_gib=round(max(s["peak"] for s in states), 6),
               setup_peak_gib=round(max(s["setup_peak"] for s in states), 6),
               peak_reserved_gib=round(max(s["reserved"] for s in states), 6),
               resident_gib=round(max(s["resident"] for s in states), 6),
               union_factor_achieved=round(sum(g.ufs) / len(g.ufs), 4),
               union_pages_mean=round(sum(g.union_pages) / len(g.union_pages), 1),
               budget_pages=g.budget_pages, num_pages=g.num_pages,
               plan_ms_mean=round(sum(g.plan_ms) / len(g.plan_ms), 4), **_mem_fields(states))
    status = [st for s in states for st in s["status"]]
    rec["graphs"] = ("no" if not a.cuda_graphs else "cpu-eager" if not cuda
                     else "eager-fallback" if "eager-fallback" in status else "yes")
    rec["fused_merge"] = ("n/a" if world == 1 else "no" if not a.fused_merge else "yes" if cuda else "cpu-fallback")
    if failed:
        rec.update(error="; ".join(s["err"] for s in failed), oom=all(s["oom"] for s in failed),
                   end_ts=time.time(), wall_s=round(time.perf_counter() - p0, 3))
        _write_json(a.out, rec)
        return 0 if rec["oom"] else 1
    step_ms = [max(col) for col in zip(*(s["steps"] for s in states))]
    comm_ms = [max(col) for col in zip(*(s["comms"] for s in states))]
    rec.update(ok=True, step_ms=[round(x, 4) for x in step_ms], mean_ms=round(sum(step_ms) / len(step_ms), 4),
               p50_ms=round(_percentile(step_ms, 50), 4), p95_ms=round(_percentile(step_ms, 95), 4),
               comm_ms_mean=round(sum(comm_ms) / len(comm_ms), 4), setup_s=round(setup_s, 3),
               wall_s=round(wall_s, 3), end_ts=end_ts, steps_s=round(steps_s, 3))
    _write_json(a.out, rec)
    if dump is not None:
        torch.save(dump, a.dump_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
