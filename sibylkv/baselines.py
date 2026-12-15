"""Baselines for the decode-step race (scripts/bench_kernels.py), on FlashInfer kernels.

  per_request         every sibling attends to every prefix page (dense, n reads of the prefix)
  shared              all siblings' queries attend to the prefix together (dense, one read; Hydragen /
                      FlashInfer cascade shared level)
  per_request_sparse  every sibling attends only to its own selected pages, gathered on its own (same
                      selections as SibylKV, no sharing: separates the gain from sharing from sparsity)

All take a PagedPrefix (NHD pages) and return (out [n, Hq, D], lse [n, Hq], natural log).
FlashInfer reports LSE in base 2; it is converted here.

kv_dtype="fp8" stores the prefix pages in float8_e4m3fn with per-tensor K/V scales (sibylkv.kv_fp8, which
records the FlashInfer v0.7.6 API this follows): every wrapper is planned with kv_data_type=float8_e4m3fn,
the query stays bf16, and run() passes k_scale / v_scale. kv_dtype="fp8_token_head" stores the same fp8 pages
with one fp32 scale per (token, kv head) instead (to_fp8_paged(granularity="token_head")): every wrapper is
planned with use_token_head_sf=True (FlashInfer forces the fa2 backend, and tensor cores for decode) and run()
passes kv_cache_sf=(k_sf, v_sf) and no k_scale / v_scale; the kernel dequantizes per token, so the LSE is of
the true logits and the base-2 conversion is unchanged. kv_dtype="bf16" (default) is unchanged.
"""
from __future__ import annotations

import math

import torch

LN2 = math.log(2.0)
KV_DTYPES = ("bf16", "fp8", "fp8_token_head")


def pages_csr(sel, length, page):
    """bool [n, num_pages] -> FlashInfer's (indptr [n+1], indices [nnz], last_page_len [n]), int32, on sel's
    device. Pages are listed in increasing order, so a sibling that selected the partial last page has it last."""
    num_pages = sel.shape[1]
    tail = length - (num_pages - 1) * page
    counts = sel.sum(1)
    indptr = torch.zeros(sel.shape[0] + 1, dtype=torch.int32, device=sel.device)
    indptr[1:] = counts.cumsum(0)
    indices = sel.nonzero()[:, 1].to(torch.int32)
    ends_on_tail = sel[:, -1]
    last = torch.where(ends_on_tail, torch.full_like(counts, tail), torch.full_like(counts, page)).to(torch.int32)
    return indptr, indices, last


def union_csr(sel, length, page):
    """bool [n, num_pages] -> the group's union as ONE FlashInfer page list: (indices [u] int32, last_page_len)
    for a shared-prefix (prefill) plan in which every sibling attends to every page any sibling picked."""
    union = sel.any(0)
    indices = union.nonzero().flatten().to(torch.int32)
    tail = length - (sel.shape[1] - 1) * page
    return indices, (tail if bool(union[-1]) else page)


class FlashInferBaselines:
    """Plans FlashInfer wrappers once per (prefix, selection) and runs them; run_* return (out, lse)."""

    def __init__(self, prefix, n, hq, scale, workspace_mb=256, kv_dtype="bf16"):
        if kv_dtype not in KV_DTYPES:
            raise ValueError(f"kv_dtype must be one of {KV_DTYPES}, got {kv_dtype!r}")
        import flashinfer

        self.fi, self.prefix, self.n, self.hq = flashinfer, prefix, n, hq
        self.hkv, self.d = prefix.k.shape[2], prefix.k.shape[3]
        self.scale = scale
        self.ws = torch.empty(workspace_mb << 20, dtype=torch.uint8, device=prefix.k.device)
        self.tc = (hq // self.hkv) not in (1, 2, 4, 8)   # plain decode kernels cover only these GQA groups
        self.kv_dtype = kv_dtype
        self.plan_extra, self.scale_bytes = {}, 0
        if kv_dtype == "fp8":
            from sibylkv.kv_fp8 import to_fp8_paged

            self.kv_prefix, k_scale, v_scale = to_fp8_paged(prefix)
            self.kv_type = torch.float8_e4m3fn
            self.run_scales = dict(k_scale=k_scale, v_scale=v_scale)
        elif kv_dtype == "fp8_token_head":
            from sibylkv.kv_fp8 import scale_bytes, to_fp8_paged

            self.kv_prefix, k_sf, v_sf = to_fp8_paged(prefix, granularity="token_head")
            self.kv_type = torch.float8_e4m3fn
            self.run_scales = dict(kv_cache_sf=(k_sf, v_sf))
            self.plan_extra = dict(use_token_head_sf=True)
            self.scale_bytes = scale_bytes(k_sf, v_sf)
            self.tc = True                                # FlashInfer forces it too; set it at construction
        else:
            self.kv_prefix, self.kv_type, self.run_scales = prefix, torch.bfloat16, {}
        self.kv = (self.kv_prefix.k, self.kv_prefix.v)

    def _decode(self, sel):
        indptr, indices, last = pages_csr(sel, self.prefix.length, self.prefix.page)
        w = self.fi.BatchDecodeWithPagedKVCacheWrapper(self.ws, "NHD", use_tensor_cores=self.tc)
        w.plan(indptr, indices, last, self.hq, self.hkv, self.d, self.prefix.page,
               q_data_type=torch.bfloat16, kv_data_type=self.kv_type, sm_scale=self.scale, **self.plan_extra)
        return w

    def plan_per_request(self):
        sel = torch.ones(self.n, self.prefix.num_pages, dtype=torch.bool, device=self.prefix.k.device)
        self.per_request = self._decode(sel)

    def plan_per_request_sparse(self, sel):
        self.per_request_sparse = self._decode(sel)

    def plan_shared(self):
        i32 = dict(dtype=torch.int32, device=self.prefix.k.device)
        tail = self.prefix.length - (self.prefix.num_pages - 1) * self.prefix.page
        w = self.fi.BatchPrefillWithPagedKVCacheWrapper(self.ws, "NHD")
        w.plan(torch.tensor([0, self.n], **i32), torch.tensor([0, self.prefix.num_pages], **i32),
               torch.arange(self.prefix.num_pages, **i32), torch.tensor([tail], **i32),
               self.hq, self.hkv, self.d, self.prefix.page, causal=False, sm_scale=self.scale,
               q_data_type=torch.bfloat16, kv_data_type=self.kv_type, **self.plan_extra)
        self.shared = w

    def plan_shared_union(self, sel):
        """FlashInfer's shared-prefix kernel over only the group's union pages (SibylKV, union attend): the union
        is read once for all siblings at FlashInfer's bandwidth. Same attention as union_decode(attend="union")."""
        i32 = dict(dtype=torch.int32, device=self.prefix.k.device)
        indices, last = union_csr(sel, self.prefix.length, self.prefix.page)
        w = self.fi.BatchPrefillWithPagedKVCacheWrapper(self.ws, "NHD")
        w.plan(torch.tensor([0, self.n], **i32), torch.tensor([0, indices.numel()], **i32), indices.to(**i32),
               torch.tensor([last], **i32), self.hq, self.hkv, self.d, self.prefix.page, causal=False,
               sm_scale=self.scale, q_data_type=torch.bfloat16, kv_data_type=self.kv_type, **self.plan_extra)
        self.shared_union = w

    def run(self, wrapper, q):
        out, lse = wrapper.run(q, self.kv, return_lse=True, **self.run_scales)
        return out.float(), lse.float() * LN2
