"""Diagnose a trained indexer checkpoint on one held-out window: per layer, where the teacher's mass sits, what
the indexer ranks first, score spread, flat rows, and hidden-state magnitudes.

  sbatch scripts/umiacs_run.sbatch scripts/diag_indexer.py --ckpt ~/sibylkv-ckpt/indexer_smoke.pt
"""
import argparse
import os
import pathlib
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv_exp import sparse_decode as sd  # noqa: E402
from sibylkv_exp.indexer_train import load_stack, log_probs, sample_rows, topk_mass_recall  # noqa: E402
from sibylkv_exp.teacher import extract_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
ap.add_argument("--doc", default="data/docs/pride_and_prejudice.txt")
ap.add_argument("--window", type=int, default=8192)
ap.add_argument("--layers", type=int, nargs="+", default=[0, 7, 15, 19, 22, 25, 27])
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sd.register()
tok = AutoTokenizer.from_pretrained(a.model)
teacher = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                               attn_implementation="sibyl_sparse").cuda().eval()
stack, meta = load_stack(a.ckpt, device="cuda")
ids = tok(pathlib.Path(a.doc).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False).input_ids
ids = torch.tensor([ids[: a.window]], device="cuda")
ex = extract_rows(teacher, ids, sample_rows(a.window, 16, 1024, torch.Generator().manual_seed(5)))
for e in ex:
    if e["layer"] not in a.layers:
        continue
    t, h, rows = e["target"].float(), e["hidden"].float(), e["rows"].cuda()
    lp = log_probs(stack[e["layer"]], h, rows)
    idx = stack[e["layer"]]
    raw = idx.scores(h[rows], rows, h, torch.arange(h.shape[0], device="cuda"))
    r = topk_mass_recall(stack, [e], 128)[0]
    top_t = t[-1].topk(5)
    top_i = lp[-1, : int(rows[-1]) + 1].topk(5)
    print(f"L{e['layer']:>2} recall@128 {r['recall']:.3f} flat {r['flat_rows']:.2f} | "
          f"target mass on pos0 {t[:, 0].mean():.3f}, top5 pos {top_t.indices.tolist()} mass {top_t.values.sum():.3f} | "
          f"indexer top5 pos {top_i.indices.tolist()} | raw score mean {raw.mean():.3g} std {raw.std():.3g} "
          f"zeros {(raw == 0).float().mean():.3f} | log_scale {idx.log_scale.item():.3f} | "
          f"hidden norm median {h.norm(dim=-1).median():.1f} max {h.norm(dim=-1).max():.1f} (pos {int(h.norm(dim=-1).argmax())})",
          flush=True)
