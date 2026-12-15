"""Phase B, Task 0a: can FlashInfer run here, and do its outputs match our reference?

Builds one shared prefix (P tokens, paged), n sibling queries, and runs
  per_request   BatchDecodeWithPagedKVCacheWrapper: every sibling reads the whole prefix (n reads)
  shared        BatchPrefillWithPagedKVCacheWrapper with all n queries as one non-causal row block
                over the prefix (cascade's shared level = Hydragen-style, one read)
checks out (and LSE, whose base is detected) against sibylkv.attention.masked_attention in fp32, and times
both with CUDA events. Exits 1 if FlashInfer cannot be imported, compiled or matched: the benchmark then
reports it as unavailable instead of substituting another kernel.

  python scripts/smoke_baselines.py --prefix-len 65536 --siblings 16 --page 16
"""
import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.attention import masked_attention  # noqa: E402


def timed(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2], times[len(times) // 4], times[(3 * len(times)) // 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-len", type=int, default=65536)
    ap.add_argument("--siblings", type=int, default=16)
    ap.add_argument("--page", type=int, default=16)
    ap.add_argument("--q-heads", type=int, default=28)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    a = ap.parse_args()
    dev = "cuda"
    t0 = time.time()
    try:
        import flashinfer
    except Exception as e:  # noqa: BLE001
        print(f"FLASHINFER UNAVAILABLE: import failed: {type(e).__name__}: {e}")
        sys.exit(1)
    print(f"flashinfer {flashinfer.__version__} on {torch.cuda.get_device_name()}, import {time.time() - t0:.1f}s")

    n, P, page, hq, hkv, d = a.siblings, a.prefix_len, a.page, a.q_heads, a.kv_heads, a.head_dim
    g = torch.Generator(device=dev).manual_seed(0)
    num_pages = -(-P // page)
    last = P - (num_pages - 1) * page
    k_pages = torch.randn(num_pages, page, hkv, d, device=dev, dtype=torch.bfloat16, generator=g)
    v_pages = torch.randn(num_pages, page, hkv, d, device=dev, dtype=torch.bfloat16, generator=g)
    q = torch.randn(n, hq, d, device=dev, dtype=torch.bfloat16, generator=g)
    scale = 1.0 / math.sqrt(d)

    # reference: sibylkv's fp32 attention over the dense prefix [Hkv, P, D]
    K = k_pages.reshape(-1, hkv, d)[:P].permute(1, 0, 2).contiguous()
    V = v_pages.reshape(-1, hkv, d)[:P].permute(1, 0, 2).contiguous()
    ref_out, ref_lse = masked_attention(q.float(), K.float(), V.float(), scale=scale)

    i32 = dict(dtype=torch.int32, device=dev)
    pages = torch.arange(num_pages, **i32)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    ok = True
    try:
        t0 = time.time()
        tc = (hq // hkv) not in (1, 2, 4, 8)   # plain decode kernels only cover these GQA group sizes
        dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=tc)
        print(f"per_request: decode wrapper, use_tensor_cores={tc} (GQA group {hq // hkv})")
        dec.plan(torch.arange(0, (n + 1) * num_pages, num_pages, **i32), pages.repeat(n),
                 torch.full((n,), last, **i32), hq, hkv, d, page, q_data_type=torch.bfloat16,
                 kv_data_type=torch.bfloat16, sm_scale=scale)
        out_d, lse_d = dec.run(q, (k_pages, v_pages), return_lse=True)
        torch.cuda.synchronize()
        print(f"per_request: plan+first run (incl. JIT) {time.time() - t0:.1f}s")

        t0 = time.time()
        pre = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
        pre.plan(torch.tensor([0, n], **i32), torch.tensor([0, num_pages], **i32), pages,
                 torch.tensor([last], **i32), hq, hkv, d, page, causal=False, sm_scale=scale,
                 q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        out_s, lse_s = pre.run(q, (k_pages, v_pages), return_lse=True)
        torch.cuda.synchronize()
        print(f"shared:      plan+first run (incl. JIT) {time.time() - t0:.1f}s")
    except Exception as e:  # noqa: BLE001
        print(f"FLASHINFER UNAVAILABLE: {type(e).__name__}: {e}")
        sys.exit(1)

    for name, out, lse in (("per_request", out_d, lse_d), ("shared", out_s, lse_s)):
        err = (out.float() - ref_out).abs().max().item()
        e_nat = (lse.float() - ref_lse).abs().max().item()
        e_log2 = (lse.float() * math.log(2) - ref_lse).abs().max().item()
        base = "natural" if e_nat < e_log2 else "log2"
        lse_err = min(e_nat, e_log2)
        good = err < 2e-2 and lse_err < 2e-2
        ok &= good
        print(f"{name:12s} max|out-ref| {err:.2e}  LSE base {base} (err {lse_err:.2e})  {'OK' if good else 'MISMATCH'}")

    for name, fn in (("per_request", lambda: dec.run(q, (k_pages, v_pages))),
                     ("shared", lambda: pre.run(q, (k_pages, v_pages)))):
        med, lo, hi = timed(fn)
        print(f"TIME {name:12s} P={P} n={n} page={page}: median {med:.3f} ms (IQR {lo:.3f}-{hi:.3f}) per layer")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
