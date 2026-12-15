"""Bytes moved per decode step, per layer, for each decoding mode, from measured overlap. Torch-free.

For a group of n siblings over a P-token shared prefix:
  per_request_sparse  n indexer scans of P keys + each sibling's own selected blocks
  sibyl               1 indexer scan + the union of the siblings' blocks, each loaded once
  hydragen            dense: all P tokens of K/V, loaded once for the whole group (no indexer)
  per_request_dense   dense: all P tokens, once per sibling

Selection works in blocks of B tokens, so a sibling that picks k tokens loads blocks_per_sibling * B
tokens (>= k). A bandwidth-bound kernel takes about bytes / memory bandwidth, so time_us below is a
lower bound for a fused kernel, not a measurement.
"""
from __future__ import annotations

from dataclasses import dataclass

MODES = ("sibyl", "per_request_sparse", "hydragen", "per_request_dense")


@dataclass(frozen=True)
class KVSpec:
    """Per-token, per-layer sizes. kv_bytes = 2 (K and V) x kv_heads x head_dim x bytes per value."""
    name: str
    kv_bytes: int
    index_bytes: int = 128     # DSA-style indexer key: one 128-dim FP8 vector per token
    bandwidth_gbs: float = 768.0  # RTX A5000 peak HBM bandwidth

    def time_us(self, nbytes: float) -> float:
        return nbytes / (self.bandwidth_gbs * 1e3)


# Qwen2.5-1.5B (2 KV heads x 128, BF16) is the model the overlap was measured on; Llama-3.1-8B
# (8 KV heads x 128, BF16) is the design doc's model, with the same overlap assumed.
SPECS = {"qwen2.5-1.5b": KVSpec("Qwen2.5-1.5B", 2 * 2 * 128 * 2),
         "llama-3.1-8b": KVSpec("Llama-3.1-8B", 2 * 8 * 128 * 2)}


def step_bytes(n: int, prefix: int, block_size: int, blocks_per_sibling: float, union_factor: float,
               spec: KVSpec) -> dict:
    """{mode: dict(kv_tokens, index_bytes, kv_bytes, total_bytes, time_us)} for one decode step, one layer."""
    own = min(blocks_per_sibling * block_size, prefix)          # tokens one sibling's blocks cover
    union = min(union_factor * own, prefix)
    plan = {"per_request_sparse": (n * own, n * prefix), "sibyl": (union, prefix),
            "hydragen": (prefix, 0), "per_request_dense": (n * prefix, 0)}
    out = {}
    for mode, (tokens, scanned) in plan.items():
        kv = tokens * spec.kv_bytes
        idx = scanned * spec.index_bytes
        out[mode] = dict(kv_tokens=tokens, index_bytes=idx, kv_bytes=kv, total_bytes=kv + idx,
                         time_us=spec.time_us(kv + idx))
    return out


def group_bytes(g: dict, spec: KVSpec, prefix: int | None = None) -> dict:
    """step_bytes for an aggregated analysis group (sibylkv_exp.analysis.aggregate)."""
    return step_bytes(g["siblings"], prefix or g["prefix_tokens"], g["block_size"],
                      g["metrics"]["blocks_per_sibling"][0], g["metrics"]["union_factor_blk"][0], spec)
