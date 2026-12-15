"""Diagnose KV quantization on a real prefix: per layer, the relative error that each precision arm adds to the
prefix keys and values, NaN/inf counts, outlier magnitudes, and the error it causes in one query's attention output.

  sbatch scripts/umiacs_run.sbatch scripts/diag_kv_quant.py --prefix-tokens 16384
"""
import argparse
import os
import pathlib
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.quant import fake_quant_kv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
ap.add_argument("--doc", default="data/docs/pride_and_prejudice.txt")
ap.add_argument("--prefix-tokens", type=int, default=16384)
ap.add_argument("--arms", nargs="+", default=["fp8", "fp8_tensor", "int4", "int4_kc"])
ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 7, 14, 21, 26, 27])
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
ids = tok(pathlib.Path(a.doc).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False).input_ids
ids = torch.tensor([ids[: a.prefix_tokens]], device="cuda")
cache = DynamicCache()
with torch.no_grad():
    for s in range(0, ids.shape[1], 4096):
        model(input_ids=ids[:, s: s + 4096], past_key_values=cache, use_cache=True, logits_to_keep=1)
print(f"prefix {ids.shape[1]} tokens, dtype {cache.layers[0].keys.dtype}, shape {tuple(cache.layers[0].keys.shape)}",
      flush=True)


def rel(a_, b_):
    return float((a_.float() - b_.float()).norm() / b_.float().norm().clamp_min(1e-30))


for li in a.layers:
    k, v = cache.layers[li].keys, cache.layers[li].values                     # [1, Hkv, P, D]
    kf = k.float()
    chan = kf.abs().amax(dim=(0, 1, 2))                                        # per channel max over tokens
    tokmax = kf.abs().amax(-1)                                                 # per (head, token) max
    print(f"L{li:>2} K: max {kf.abs().max():.1f} median|x| {kf.abs().median():.3f} top3 channels max "
          f"{[round(x, 1) for x in chan.topk(3).values.tolist()]} median channel max {chan.median():.2f} | "
          f"per-token max/median ratio {float((tokmax / kf.abs().median(-1).values.clamp_min(1e-6)).median()):.1f} | "
          f"V: max {v.float().abs().max():.2f}", flush=True)
    hq, hkv, d = model.config.num_attention_heads, k.shape[1], k.shape[-1]
    q = torch.randn(1, hq, 1, d, device="cuda", dtype=torch.float32) * kf.std()
    def attn(kk, vv):
        kk = kk.float().repeat_interleave(hq // hkv, 1)
        vv = vv.float().repeat_interleave(hq // hkv, 1)
        return torch.softmax(q @ kk.transpose(-1, -2) / d ** 0.5, -1) @ vv
    ref = attn(k, v)
    for arm in a.arms:
        kq, vq = fake_quant_kv(k, v, arm)
        bad = int((~torch.isfinite(kq)).sum() + (~torch.isfinite(vq)).sum())
        zero_k = float(((kq == 0) & (k != 0)).float().mean())
        print(f"     {arm:10s} relerr K {rel(kq, k):.4f} V {rel(vq, v):.4f} | nonfinite {bad} | K flushed-to-zero "
              f"{100 * zero_k:.1f}% | attn-out relerr {rel(attn(kq, vq), ref):.4f}", flush=True)
