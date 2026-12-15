"""Real FP8 (e4m3) storage of the shared prefix KV for the FlashInfer paths.

One fp32 scale per tensor (K and V separately): x_fp8 = x / scale with scale = max|x| / 448 (448 = largest
finite float8_e4m3fn), so dequantized x ~= x_fp8 * scale. This is the scheme FlashInfer's FP8 KV kernels
take: verified against FlashInfer v0.7.6 source (github.com/flashinfer-ai/flashinfer, tag v0.7.6,
flashinfer/prefill.py BatchPrefillWithPagedKVCacheWrapper and flashinfer/decode.py
BatchDecodeWithPagedKVCacheWrapper; flashinfer/utils.py is_fa3_backend_supported):

  plan(..., q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, o_data_type=None -> q dtype)
  run(q, (k_cache, v_cache), q_scale=None, k_scale: float, v_scale: float, return_lse=True)
      k_scale is folded into the softmax scale (sm_scale *= k_scale, before the kernel, so the returned LSE
      is that of the true logits); v_scale multiplies the output after the kernel (out *= v_scale; a Python
      float exactly 1.0 is skipped). LSE is base 2 by default (prefill run also takes lse_base="ln"; decode
      run has no lse_base), so baselines.FlashInferBaselines keeps converting it with LN2.
  With a bf16 query and an fp8 KV cache, backend="auto" resolves to FA2 on every arch (FA3 FP8 KV needs an
  FP8 query), on both A5000 (sm86) and H100 (sm90a). The query stays bf16.

Only the KV storage is quantized; scales are two Python floats (8 bytes per prefix, not counted by kv_bytes).

granularity="token_head": one fp32 scale per (token, kv head) instead, scale = max|x| over head_dim / 448
(a zero row and the padded tail slots of the last page get 1.0), returned as float32 tensors k_sf, v_sf of
shape [num_pages, page, Hkv] (the NHD page layout minus head_dim, contiguous). 4 bytes per 128 values at
head_dim 128 (8.25 effective bits); scale_bytes() counts them. Verified against the same FlashInfer v0.7.6
source (line numbers at that tag):

  decode.py:2147  BatchDecodeWithPagedKVCacheWrapper.plan(indptr, indices, last_page_len, num_qo_heads,
                      num_kv_heads, head_dim, page_size, *deprecated_positional_args, **kwargs)
                  -> decode.py:2304 _plan_impl(..., *, ..., q_data_type="float16", kv_data_type=None, ...,
                      sm_scale=None, ..., use_token_head_sf: bool = False)
                  decode.py:2424-2472: requires fp8 (e4m3/e5m2) kv_data_type, fp16/bf16 q (bf16 on SM80+),
                      head_dim % 16 == 0; backend "auto" -> "fa2"; forces self._use_tensor_cores = True (the
                      CUDA-core decode kernel has no token-head-scale support; decode reuses the fa2 prefill
                      kernel).
  decode.py:3253  run(q, paged_kv_cache, *args, q_scale=None, k_scale=None, v_scale=None, out=None, lse=None,
                      return_lse=False, enable_pdl=None, window_left=None, sinks=None, q_len_per_req=None,
                      skip_softmax_threshold_scale_factor=None,
                      kv_cache_sf: Optional[Union[Tensor, Tuple[Tensor, Tensor]]] = None)
                  docstring (3355): "With ``use_token_head_sf=True`` (plan time), ``kv_cache_sf`` must be a
                      ``(k_sf, v_sf)`` tuple of ``float32`` tensors mirroring the KV layout minus ``head_dim``:
                      ``[num_pages, page_size, num_kv_heads]`` if :attr:`kv_layout` is ``NHD``"; checked at
                      3425-3466 (tuple of two, float32, exact shape); passed to the fa2 paged_run at 3949-3950.
  prefill.py:4000 BatchPrefillWithPagedKVCacheWrapper.plan(qo_indptr, paged_kv_indptr, paged_kv_indices,
                      paged_kv_last_page_len, num_qo_heads, num_kv_heads, head_dim_qk, page_size,
                      head_dim_vo=None, custom_mask=None, packed_custom_mask=None, causal=False, ...,
                      sm_scale=None, ..., q_data_type="float16", kv_data_type=None, o_data_type=None, ...,
                      use_token_head_sf: bool = False)
                  prefill.py:4373-4412: same checks (head_dim_qk and head_dim_vo % 16), backend -> "fa2"; no
                      restriction on causal, so the causal=False shared-prefix plans take it.
  prefill.py:5185 run(q, paged_kv_cache, *args, q_scale=None, k_scale=None, v_scale=None, out=None, lse=None,
                      return_lse=False, lse_base="log2", lse_layout="NH", enable_pdl=None, window_left=None,
                      sinks=None, kv_cache_sf: Optional[Union[Tensor, Tuple[Tensor, Tensor]]] = None, ...)
                  docstring (5299): same (k_sf, v_sf) float32 [num_pages, page_size, num_kv_heads] (NHD)
                      contract; checked at 5497-5610; passed to paged_run at 5900-5901.
  aot.py:252,418  the prebuilt fa2 modules include use_token_head_sf=True variants for fp16/bf16 q x fp8 kv
                  ("Token-head scale decode reuses the prefill (tensor-core) module", aot.py:270).
  The scales are dequantized inside the kernel, so the per-tensor k_scale / v_scale floats are NOT passed
  (left None = 1.0): sm_scale stays the plain softmax scale and the returned LSE is of the true logits.
  Both wrappers we use (prefill paged causal=False, decode paged) support it; none keeps per-tensor.
"""
from __future__ import annotations

import torch

from sibylkv.paged import PagedPrefix

E4M3_MAX = 448.0


def _fp8(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    amax = x.float().abs().max().item() if x.numel() else 0.0
    scale = amax / E4M3_MAX if amax > 0 else 1.0           # all-zero tensor: any scale works, keep it finite
    q = (x.float() / scale).clamp_(-E4M3_MAX, E4M3_MAX)    # clamp: an overflow would cast to NaN, not saturate
    return q.to(torch.float8_e4m3fn), float(scale)


def _fp8_token_head(x: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[num_pages, page, Hkv, D] -> (fp8 same shape, float32 scales [num_pages, page, Hkv])."""
    num_pages, page, hkv, _ = x.shape
    xf = x.float()
    sf = xf.abs().amax(-1) / E4M3_MAX
    sf = torch.where(sf > 0, sf, torch.ones_like(sf))      # zero row: keep the scale finite
    sf.view(num_pages * page, hkv)[length:] = 1.0           # padded tail slots of the last page
    q = (xf / sf[..., None]).clamp_(-E4M3_MAX, E4M3_MAX)
    return q.to(torch.float8_e4m3fn), sf.contiguous()


def to_fp8_paged(prefix: PagedPrefix, granularity: str = "tensor"):
    """PagedPrefix (bf16/fp16/fp32 pages) -> (same layout in float8_e4m3fn, k_scale, v_scale).

    granularity="tensor" (default): k_scale, v_scale are Python floats (one per tensor).
    granularity="token_head": k_scale, v_scale are float32 tensors [num_pages, page, Hkv] (FlashInfer's k_sf, v_sf).
    """
    if granularity not in ("tensor", "token_head"):
        raise ValueError(f"granularity must be 'tensor' or 'token_head', got {granularity!r}")
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("this torch build has no float8_e4m3fn")
    if granularity == "token_head":
        k, k_scale = _fp8_token_head(prefix.k, prefix.length)
        v, v_scale = _fp8_token_head(prefix.v, prefix.length)
    else:
        k, k_scale = _fp8(prefix.k)
        v, v_scale = _fp8(prefix.v)
    return PagedPrefix(k, v, prefix.page, prefix.length), k_scale, v_scale


def kv_bytes(prefix: PagedPrefix) -> int:
    """Bytes of K + V page storage (padding of the last page included; scales excluded)."""
    return prefix.k.numel() * prefix.k.element_size() + prefix.v.numel() * prefix.v.element_size()


def scale_bytes(k_scale, v_scale) -> int:
    """Bytes of the scales to_fp8_paged returned: 0 for per-tensor floats, the fp32 tensors for token_head."""
    return sum(s.numel() * s.element_size() for s in (k_scale, v_scale) if isinstance(s, torch.Tensor))
