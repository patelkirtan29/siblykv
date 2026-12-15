"""Phase B, Task 0b: can we extract indexer-training targets from Qwen2.5-7B-1M on one A5000?

One window of --window tokens, --rows sampled query rows, all layers. Reports peak GPU memory, seconds per
window, and the size one window's examples would take on disk (hidden states + targets, bf16/fp16).
Go/no-go for Task 6: peak < 20 GB and < 30 s per window.
"""
import argparse
import os
import pathlib
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv_exp import sparse_decode as sd  # noqa: E402
from sibylkv_exp.teacher import extract_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
ap.add_argument("--doc", default="data/docs/origin_of_species.txt")
ap.add_argument("--window", type=int, default=8192)
ap.add_argument("--rows", type=int, default=64)
ap.add_argument("--windows", type=int, default=3)
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sd.register()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sibyl_sparse").cuda().eval()
print(f"model loaded: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
ids_all = tok(pathlib.Path(a.doc).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False).input_ids
g = torch.Generator().manual_seed(0)
for w in range(a.windows):
    start = w * a.window
    ids = torch.tensor([ids_all[start: start + a.window]], device="cuda")
    rows = torch.randperm(a.window - 1024, generator=g)[: a.rows].sort().values + 1024   # decode-like: deep rows
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    out = extract_rows(model, ids, rows)
    torch.cuda.synchronize()
    dt = time.time() - t0
    mb = sum(o["hidden"].numel() * 2 + o["target"].numel() * 2 for o in out) / 2**20
    ok_rows = all(torch.allclose(o["target"].sum(-1), torch.ones(a.rows, device="cuda"), atol=1e-3) for o in out)
    print(f"window {w}: {len(out)} layers, {dt:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"{mb:.0f} MB per window on disk (hidden bf16 + target fp16), rows sum to 1: {ok_rows}", flush=True)
    del out
