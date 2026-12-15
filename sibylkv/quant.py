"""KV precision options the scheduler chooses from: BF16 / FP8 / INT4 (+ per-tensor FP8, KIVI-style INT4).

These are *fake-quant* reference implementations (quantize then dequantize)
so accuracy under each precision can be measured now. Real memory/bandwidth
savings need packed storage + fused dequant kernels (TODO).
"""
from __future__ import annotations

import torch

PRECISIONS = ("bf16", "fp8", "int4", "fp8_tensor", "int4_kc")
INT4_KC_KEY_GROUP = 128   # int4_kc: tokens per key group (one scale per channel per G tokens)
INT4_KC_VALUE_GROUP = 32  # int4_kc: channels per value group (one scale per token per 32 channels)
# Effective storage bits per KV element, scales included:
#   fp8        e4m3, one fp32 scale per 128-value head vector: (128*8 + 32) / 128 = 8.25
#   int4       symmetric, one fp16 scale per group of 32:      (32*4 + 16) / 32  = 4.5
#   fp8_tensor e4m3, one scale per layer K (and one per V) tensor: 8 + 2 scalars/layer ~= 8.0
#   int4_kc    keys 4 + 16/G (fp16 scale per channel per G tokens), values 4 + 16/32;
#              reported as the K/V mean: ((4 + 16/G) + (4 + 16/32)) / 2 = 4.3125 at G=128
# These are nominal format bits; other code relies on them, so leave them. The real store (--kv-store real)
# keeps fp32 scales, so int4_kc there is ((4 + 32/G) + (4 + 32/32)) / 2 = 4.625 bits on quantized layers.
# Measured on Qwen2.5-7B-1M with layers 0/1/27 kept bf16: 57,344 / 32,544 / 20,944 bytes per token for
# bf16 / fp8 / int4_kc = 16 / 9.08 / 5.84 effective bits (scheduler_eval --bits fp8:9.08,int4_kc:5.84).
EFFECTIVE_BITS = {
    "bf16": 16.0, "fp8": 8.25, "int4": 4.5, "fp8_tensor": 8.0,
    "int4_kc": ((4 + 16 / INT4_KC_KEY_GROUP) + (4 + 16 / INT4_KC_VALUE_GROUP)) / 2,
}
BYTES_PER_ELEM = {p: b / 8 for p, b in EFFECTIVE_BITS.items()}


def fake_quant(x, precision: str, group: int = 32):
    """Quantize-dequantize along the last (head_dim) dim."""
    if precision == "bf16":
        return x.to(torch.bfloat16).to(x.dtype)
    xf = x.float()
    if precision == "fp8":  # e4m3, per-vector scale
        scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
        return ((xf / scale).to(torch.float8_e4m3fn).float() * scale).to(x.dtype)
    if precision == "fp8_tensor":  # e4m3, ONE scale for the whole tensor (the real per-tensor FP8 path)
        scale = xf.abs().amax().clamp_min(1e-12) / 448.0
        return ((xf / scale).to(torch.float8_e4m3fn).float() * scale).to(x.dtype)
    if precision == "int4":  # symmetric, group-wise along head_dim
        d = xf.shape[-1]
        if group <= 0 or d % group != 0:
            raise ValueError(f"int4 group size {group} must divide head_dim {d}")
        g = xf.reshape(*xf.shape[:-1], d // group, group)
        scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
        return ((g / scale).round().clamp(-8, 7) * scale).reshape(xf.shape).to(x.dtype)
    if precision == "int4_kc":
        raise ValueError("int4_kc quantizes keys and values differently; use fake_quant_kv(k, v, 'int4_kc')")
    raise ValueError(precision)


def _int4_per_channel(x, group: int):
    """Symmetric int4 along the token axis (dim -2): one scale per channel per `group` consecutive tokens;
    a last partial group gets its own scale."""
    xf = x.float()
    out = torch.empty_like(xf)
    for s in range(0, xf.shape[-2], group):
        g = xf[..., s:s + group, :]
        scale = g.abs().amax(-2, keepdim=True).clamp_min(1e-12) / 7.0
        out[..., s:s + group, :] = (g / scale).round().clamp(-8, 7) * scale
    return out.to(x.dtype)


def fake_quant_kv(k, v, precision: str, key_group: int = INT4_KC_KEY_GROUP):
    """Quantize-dequantize one layer's K and V, [..., Hkv, P, D] (sequence on dim -2) -> (k_q, v_q).

    int4_kc is KIVI-style (arXiv:2402.02750) but symmetric round-to-nearest: keys per channel over groups of
    `key_group` tokens, values per token over groups of 32 channels (= plain int4). Every other arm quantizes
    K and V independently with fake_quant (fp8_tensor: one scale for K, one for V)."""
    if precision == "int4_kc":
        if key_group <= 0:
            raise ValueError(f"int4_kc key group {key_group} must be positive")
        return _int4_per_channel(k, key_group), fake_quant(v, "int4", INT4_KC_VALUE_GROUP)
    return fake_quant(k, precision), fake_quant(v, precision)
