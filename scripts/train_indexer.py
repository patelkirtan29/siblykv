"""Phase B, Task 6: distil a lightning indexer per layer from Qwen2.5-7B-Instruct-1M on one A5000.

Streams 8K-token windows of the training documents through the frozen model (teacher.extract_rows: one fused
causal pass, head-summed attention at --rows sampled deep query rows), trains every layer's indexer on each
window, and drops the window. Held-out windows of --heldout-doc are extracted once and kept on the CPU for
evaluation: KL to the teacher and top-k attention-mass recall (indexer top-k mass / oracle top-k mass).

  sbatch scripts/umiacs_train_indexer.sbatch            # defaults below; checkpoint goes to ~/sibylkv-ckpt
"""
import argparse
import json
import os
import pathlib
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv_exp import sparse_decode as sd  # noqa: E402
import functools  # noqa: E402

from sibylkv_exp.indexer_train import (IndexerStack, load_stack, mixed_windows, parse_mix, sample_rows,  # noqa: E402
                                       save_stack, train)
from sibylkv_exp.teacher import extract_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
ap.add_argument("--train-docs", nargs="+", default=["data/docs/origin_of_species.txt",
                                                     "data/docs/federalist_papers.txt"])
ap.add_argument("--heldout-doc", default="data/docs/pride_and_prejudice.txt")
ap.add_argument("--window", type=int, default=8192)
ap.add_argument("--rows", type=int, default=64)
ap.add_argument("--min-row", type=int, default=1024, help="query rows are sampled from [min_row, window)")
ap.add_argument("--passes", type=int, default=6, help="passes over the training docs, each with shifted windows")
ap.add_argument("--steps-per-window", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n-heads", type=int, default=8)
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--rope-dim", type=int, default=32)
ap.add_argument("--heldout-windows", type=int, default=2)
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--max-minutes", type=float, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--length-mix", default=None,
                help="mixed window lengths 'L:weight,...' (e.g. 8192:1,32768:2,65536:2,131072:2): each window draws a "
                     "length by weight and a random start in a long-enough training doc; replaces --window/--passes")
ap.add_argument("--heldout-lengths", type=int, nargs="+", default=None, help="held-out window lengths (default --window)")
ap.add_argument("--device-map", default=None, help="'auto' splits the teacher over every visible GPU")
ap.add_argument("--hidden-device", default=None, help="'cpu' keeps captured hidden states in CPU memory (long windows)")
ap.add_argument("--extract-chunk", type=int, default=None,
                help="run each window through the teacher this many tokens at a time with a KV cache (long windows)")
ap.add_argument("--init-ckpt", default=None, help="start from this IndexerStack checkpoint (warm start)")
ap.add_argument("--ckpt", default=None, help="default ~/sibylkv-ckpt/indexer_<model>.pt (kept off the repo)")
ap.add_argument("--outdir", default=None, help="default results/indexer_train/<model>")
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

name = a.model.split("/")[-1]
ckpt = pathlib.Path(a.ckpt or pathlib.Path.home() / "sibylkv-ckpt" / f"indexer_{name}.pt")
outdir = pathlib.Path(a.outdir or f"results/indexer_train/{name}")
outdir.mkdir(parents=True, exist_ok=True)
log_path = outdir / "log.jsonl"
log_path.write_text("")


def log(rec):
    print(json.dumps(rec), flush=True)
    with log_path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


sd.register()
tok = AutoTokenizer.from_pretrained(a.model)
kw = dict(dtype=torch.bfloat16, attn_implementation="sibyl_sparse")
teacher = AutoModelForCausalLM.from_pretrained(a.model, **kw, **({"device_map": a.device_map} if a.device_map else {}))
teacher = (teacher if a.device_map else teacher.cuda()).eval()
dev = teacher.get_input_embeddings().weight.device               # inputs, and the indexers, live here
extract = functools.partial(extract_rows, hidden_device=a.hidden_device, chunk=a.extract_chunk)
for p in teacher.parameters():
    p.requires_grad_(False)
cfg = teacher.config
rope_theta = getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta",
                                                                                                   10000.0)
log(dict(kind="setup", model=a.model, layers=cfg.num_hidden_layers, hidden=cfg.hidden_size, rope_theta=rope_theta,
         gpu=torch.cuda.get_device_name(), gpus=torch.cuda.device_count(),
         model_gib=round(sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30, 2),
         args=vars(a)))


def tokens(path):
    return tok(pathlib.Path(path).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False).input_ids


gen = torch.Generator().manual_seed(a.seed)
docs = [tokens(p) for p in a.train_docs]


def windows():
    """Each pass shifts the window grid by a different offset and shuffles the windows of all docs; with
    --length-mix, endless windows of mixed lengths instead (the time budget ends training)."""
    if a.length_mix:
        for w in mixed_windows(docs, parse_mix(a.length_mix), gen):
            yield w.to(dev)
        return
    for p in range(a.passes):
        off = int(p * 0.37 * a.window) % a.window
        starts = [(d, s) for d, ids in enumerate(docs) for s in range(off, len(ids) - a.window + 1, a.window)]
        for i in torch.randperm(len(starts), generator=gen).tolist():
            d, s = starts[i]
            yield torch.tensor([docs[d][s: s + a.window]], device=dev)


held_ids = tokens(a.heldout_doc)
held = []
for L in a.heldout_lengths or [a.window]:
    span = len(held_ids) - L
    for j in range(a.heldout_windows):
        s = int(j * span / max(a.heldout_windows - 1, 1))
        ids = torch.tensor([held_ids[s: s + L]], device=dev)
        ex = extract(teacher, ids, sample_rows(L, a.rows, a.min_row, torch.Generator().manual_seed(1000 + j)))
        held.append([dict(e, hidden=e["hidden"].cpu(), target=e["target"].cpu(), rows=e["rows"].cpu()) for e in ex])
log(dict(kind="data", train_tokens=[len(d) for d in docs], heldout_tokens=len(held_ids),
         heldout=[(L, a.heldout_windows) for L in (a.heldout_lengths or [a.window])],
         length_mix=parse_mix(a.length_mix) if a.length_mix else None))

torch.manual_seed(a.seed)
if a.init_ckpt:
    stack, init_meta = load_stack(os.path.expanduser(a.init_ckpt), device=dev)
    log(dict(kind="init", ckpt=a.init_ckpt, last_eval_window=init_meta.get("last_eval", {}).get("window")))
else:
    stack = IndexerStack(cfg.hidden_size, cfg.num_hidden_layers, n_heads=a.n_heads, head_dim=a.head_dim,
                         rope_dim=a.rope_dim, rope_theta=rope_theta).to(dev)
opt = torch.optim.AdamW(stack.parameters(), lr=a.lr, weight_decay=0.0)
meta = dict(model=a.model, window=a.window, length_mix=a.length_mix, rows=a.rows, train_docs=a.train_docs,
            heldout_doc=a.heldout_doc, init_ckpt=a.init_ckpt)


def log_and_ckpt(rec):
    log(rec)
    if rec["kind"] == "eval" and rec["window"] > 0:
        save_stack(stack, ckpt, meta=dict(meta, last_eval=rec))


t0 = time.time()
for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
k_list = (256, 1024) if a.length_mix else (a.window // 64, a.window // 32)
recs = train(teacher, windows(), held, stack, opt, rows=a.rows, min_row=a.min_row,
             steps_per_window=a.steps_per_window, k_list=k_list, eval_every=a.eval_every,
             max_seconds=a.max_minutes * 60, log=log_and_ckpt, gen=gen, extract=extract)
evals = [r for r in recs if r["kind"] == "eval"]
summary = dict(model=a.model, checkpoint=str(ckpt), minutes=round((time.time() - t0) / 60, 1),
               windows=max(r["window"] for r in recs if r["kind"] == "train"),
               peak_gib=round(max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30, 2),
               untrained=evals[0], final=evals[-1], args=vars(a))
(outdir / "summary.json").write_text(json.dumps(summary, indent=1))
save_stack(stack, ckpt, meta=dict(meta, last_eval=evals[-1]))
log(dict(kind="done", **{k: summary[k] for k in ("minutes", "windows", "peak_gib", "checkpoint")}))
