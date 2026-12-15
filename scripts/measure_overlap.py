"""Week 1 / contribution 1: measure sibling top-k overlap and how it decays.

Best-of-n setting: n siblings sample from the same prompt (document + question).
At every decode step and layer we take each sibling's ORACLE top-k over the
shared prefix (the model's true attention probabilities summed over heads -
the stand-in for a trained indexer) and record how much the siblings' picks
overlap, at token and block granularity.

  python scripts/measure_overlap.py                       # defaults: Qwen2.5-1.5B, 16K prefix, 8 siblings
  python scripts/measure_overlap.py --doc report.txt --question "..." --model meta-llama/Llama-3.1-8B-Instruct

Many-questions setting (--workload many_questions): siblings share the document but each asks a different
question (from --questions-file, one per line, else a built-in bank; chosen deterministically from --seed).
The shared prefix is the longest common token prefix; each sibling's own question tokens form its suffix.
For sweeps use scripts/run_sweep.py, which calls this script once per configuration.

--sibling-batch c decodes the siblings c at a time (each batch from a copy of the one prefill), for groups
or models whose per-sibling KV copies do not fit together. Siblings decode independently, so the
selections are the same kind of sample; only the random draws differ from a single batch. Overlap metrics
are computed over all n siblings once every batch has finished.

Outputs results/overlap_<tag>.csv (step x layer), a plot, and the sampled texts.
"""
import argparse
import copy
import csv
import json
import os
import pathlib
import sys
import time

_T0 = time.time()


def stamp(msg):
    """Timestamped progress line: a process stuck importing or loading otherwise looks hung."""
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - _T0:.0f}s] {msg}", flush=True)


stamp("importing torch")
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv import implied_overlap, pairwise_jaccard, select_topk, selection_mask  # noqa: E402
from sibylkv.sparse import block_sets  # noqa: E402
from sibylkv_exp.workloads import (DEFAULT_QUESTIONS, build_suffix_batch, load_questions,  # noqa: E402
                                   select_questions, split_shared_prefix)

stamp(f"imported torch {torch.__version__}")


def load_document(path, exts=(".py", ".md", ".txt", ".rst", ".tex")):
    p = pathlib.Path(path)
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="ignore")
    parts = [f"### FILE: {f.relative_to(p)}\n{f.read_text(encoding='utf-8', errors='ignore')}"
             for f in sorted(p.rglob("*")) if f.suffix in exts and f.is_file()]
    return "\n\n".join(parts)


def write_atomic(path, write):
    """write(fh) to <path>.tmp then rename, so an interrupted run never leaves a truncated output
    that the sweep runner could mistake for a finished one."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="") as f:
        write(f)
    os.replace(tmp, path)


def cache_storage_bytes(cache):
    """Bytes of distinct storage behind a DynamicCache's K/V tensors (new `.layers` API or older
    `.key_cache`/`.value_cache` lists). Measures whether sibling KV is shared or physically copied."""
    if hasattr(cache, "layers"):
        ts = [t for layer in cache.layers for t in (getattr(layer, "keys", None), getattr(layer, "values", None))]
    else:
        ts = list(getattr(cache, "key_cache", [])) + list(getattr(cache, "value_cache", []))
    seen = {}
    for t in ts:
        if isinstance(t, torch.Tensor) and t.numel():
            st = t.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
    return sum(seen.values())


def load_model(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stamp(f"loading {name}")
    tok = AutoTokenizer.from_pretrained(name)
    # eager attention so the model returns attention probabilities (the oracle scores)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16,
                                                 attn_implementation="eager").cuda().eval()
    stamp("model loaded")
    return tok, model


def eos_ids(tok, model):
    """Every end-of-sequence id: the tokenizer's, Qwen's <|im_end|>, and the generation config's list
    (Llama-3.1-Instruct ends turns with <|eot_id|> and also has <|end_of_text|>)."""
    ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    gen = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids += list(gen) if isinstance(gen, (list, tuple)) else [gen]
    return sorted({t for t in ids if isinstance(t, int) and t >= 0})


def distinct_prefix_counts(tokens):
    """tokens: per-sibling lists of sampled ids -> number of distinct sequences among the siblings'
    first t+1 tokens, for every t."""
    labels, out = [0] * len(tokens), []
    for t in range(len(tokens[0])):
        keys = {}
        labels = [keys.setdefault((labels[i], seq[t]), len(keys)) for i, seq in enumerate(tokens)]
        out.append(len(keys))
    return out


def decode_siblings(model, cache, P, sibs, steps, sample, topk, edge, first_logits, suffix=None, log=print):
    """Decode the siblings in `sibs` (a range of indices into the group) for `steps` steps. `cache` holds
    the prefill repeated once per sibling in `sibs`; `first_logits` [1, V] are the prefill's last logits
    (best_of_n), or None when each sibling's own suffix comes first (many_questions: rows of `suffix`).

    At every step and layer, records each sibling's oracle top-k over the shared prefix (attention
    probabilities summed over heads) and the attention mass behind it. Returns, on the CPU:
      idx     per step: int32 [layers, c, k] token ids
      mass    per step: [3, layers, c] = share of mass in the top-k (mean over heads), mass on the edge
              tokens (summed over heads), total prefix mass (summed over heads)
      tokens  int64 [c, steps + 1] sampled ids"""
    c, rows = len(sibs), list(sibs)
    attn_mask = pos_next = None
    with torch.no_grad():
        if suffix is not None:
            dev = next(model.parameters()).device
            pick = lambda key: torch.tensor([suffix[key][i] for i in rows], device=dev)
            attn_mask = torch.cat([torch.ones(c, P, dtype=torch.long, device=dev), pick("attention_mask")], 1)
            pos_next = torch.tensor([suffix["lengths"][i] for i in rows], device=dev) + P
            out = model(input_ids=pick("input_ids"), attention_mask=attn_mask, position_ids=pick("position_ids"),
                        past_key_values=cache, use_cache=True)
            first_logits = out.logits[:, -1]
        else:
            first_logits = first_logits.expand(c, -1)
        nxt = sample(first_logits)
        gen, idx_s, mass_s = [nxt], [], []
        t0 = time.time()
        for step in range(steps):
            kw = {}
            if suffix is not None:
                attn_mask = torch.cat([attn_mask, torch.ones_like(attn_mask[:, :1])], 1)
                kw = dict(attention_mask=attn_mask, position_ids=(pos_next + step)[:, None])
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True, output_attentions=True, **kw)
            idx_l, mass_l = [], []
            for att in out.attentions:  # att [c, Hq, 1, T]
                probs = att[:, :, 0, :P].float()
                idx = select_topk(probs.sum(1), topk)       # oracle indexer score [c, P] -> top-k
                mask = selection_mask(idx, P)
                idx_l.append(idx.to(torch.int32))
                mass_l.append(torch.stack([
                    ((probs * mask[:, None, :]).sum(-1) / probs.sum(-1).clamp_min(1e-9)).mean(1),
                    (probs * edge).sum(-1).sum(1), probs.sum(-1).sum(1)]))
            idx_s.append(torch.stack(idx_l).cpu())
            mass_s.append(torch.stack(mass_l, 1).cpu())
            nxt = sample(out.logits[:, -1])
            gen.append(nxt)
            if step % 64 == 0 or step == steps - 1:
                log(f"siblings {sibs.start}-{sibs.stop - 1}: step {step:4d} [{time.time() - t0:.0f}s]")
    return dict(idx=idx_s, mass=mass_s, tokens=torch.cat(gen, 1).cpu())


def overlap_rows(recs, P, block_size, edge):
    """Per (step, layer) overlap metrics over ALL siblings, from decode_siblings records (one per batch,
    in sibling order). Returns (rows, idx_by_step: per step int32 [layers, n, k])."""
    tokens = torch.cat([r["tokens"] for r in recs]).tolist()
    distinct = distinct_prefix_counts(tokens)
    rows, idx_by_step = [], []
    for step in range(len(recs[0]["idx"])):
        idx_all = torch.cat([r["idx"][step] for r in recs], 1)
        cap, edge_m, tot = torch.cat([r["mass"][step] for r in recs], 2)
        idx_by_step.append(idx_all)
        for layer in range(idx_all.shape[0]):
            mask = selection_mask(idx_all[layer].to(edge.device, torch.long), P)
            blk = block_sets(mask, block_size)
            blk_mid = block_sets(mask & ~edge, block_size)  # same picks, edge tokens dropped
            rows.append(dict(step=step, layer=layer, n_distinct=distinct[step],
                             jaccard_tok=round(pairwise_jaccard(mask), 4),
                             jaccard_blk=round(pairwise_jaccard(blk), 4),
                             # union of the siblings' top-k tokens / one sibling's top-k (token-level gather)
                             union_factor_tok=round(float(mask.any(0).sum() / mask.float().sum(1).mean()), 4),
                             union_factor_blk=round(float(blk.any(0).sum() / blk.float().sum(1).mean()), 4),
                             implied_overlap_blk=round(implied_overlap(blk), 4),
                             blocks_per_sibling=round(float(blk.float().sum(1).mean()), 1),
                             prefix_mass_in_topk=round(float(cap[layer].mean()), 4),
                             jaccard_blk_mid=round(pairwise_jaccard(blk_mid), 4),
                             union_factor_blk_mid=round(float(blk_mid.any(0).sum()
                                                              / blk_mid.float().sum(1).mean().clamp_min(1)), 4),
                             # blocks every sibling picked, as a share of the blocks any sibling picked
                             core_frac_blk=round(float(blk.all(0).sum() / blk.any(0).sum().clamp_min(1)), 4),
                             # attention mass on the edge tokens (sink + recency), over all siblings and heads
                             edge_mass=round(float(edge_m[layer].sum() / tot[layer].sum()), 4)))
    return rows, idx_by_step


def main(argv=None, models=None):
    """argv=None reads sys.argv. `models` is an optional {name: (tok, model)} cache that lets a sweep
    run many configs in one process (sibylkv_exp.runner.InProcessExecutor) without reloading."""
    import asyncio  # default document: the asyncio source tree ("many users, one codebase")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--doc", default=os.path.dirname(asyncio.__file__))
    ap.add_argument("--question", default="Explain how the event loop schedules and runs callbacks and "
                                          "coroutines. Cite the specific classes and functions involved.")
    ap.add_argument("--workload", choices=["best_of_n", "many_questions"], default="best_of_n",
                    help="best_of_n: siblings share the whole prompt; many_questions: share the document, "
                         "ask different questions")
    ap.add_argument("--questions-file", default=None, help="many_questions: one question per line")
    ap.add_argument("--prefix-tokens", type=int, default=16384, help="document truncated to this many tokens")
    ap.add_argument("--siblings", type=int, default=8)
    ap.add_argument("--sibling-batch", type=int, default=0,
                    help="decode this many siblings at a time (0 = all at once); see the module docstring")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--topk", type=int, default=512, help="tokens selected per sibling (doc: 2048 of 64K = 3%%)")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--chunk", type=int, default=2048, help="prefill chunk (eager attention memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--edge-tokens", type=int, default=64,
                    help="the *_mid metrics ignore this many tokens at each end of the prefix (attention sink "
                         "at the start, recency window at the end), which every sibling picks regardless of content")
    ap.add_argument("--save-selections", action="store_true",
                    help="also write overlap_<tag>_selections.pt: every sibling's top-k token ids at every layer "
                         "for the --selection-steps, for scripts/bench_decode.py --replay")
    ap.add_argument("--selection-steps", default="0,32,64,-1", help="comma-separated; -1 = last step")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args(argv)

    if models is None:
        models = {}
    if a.model not in models:
        models.clear()  # one model resident at a time
        models[a.model] = load_model(a.model)
    tok, model = models[a.model]
    torch.manual_seed(a.seed)
    GiB = 2 ** 30
    t_run = time.time()
    torch.cuda.reset_peak_memory_stats()
    perf = dict(gpu=torch.cuda.get_device_name(), model_gib=round(torch.cuda.memory_allocated() / GiB, 3))

    doc_ids = tok(load_document(a.doc), add_special_tokens=False).input_ids[: a.prefix_tokens]
    doc = tok.decode(doc_ids)
    questions = suffix = None
    if a.workload == "many_questions":
        bank = load_questions(a.questions_file) if a.questions_file else list(DEFAULT_QUESTIONS)
        questions = select_questions(bank, a.siblings, a.seed)
        prompts = []
        for q in questions:
            enc = tok.apply_chat_template([{"role": "user", "content": f"<document>\n{doc}\n</document>\n\n{q}"}],
                                          add_generation_prompt=True)
            prompts.append(list(enc["input_ids"] if hasattr(enc, "keys") else enc))
        prefix_ids, suffixes = split_shared_prefix(prompts)
        ids = torch.tensor([prefix_ids], device="cuda")
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        suffix = build_suffix_batch(suffixes, pad_id, len(prefix_ids))
    else:
        msgs = [{"role": "user", "content": f"<document>\n{doc}\n</document>\n\n{a.question}"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
    P = ids.shape[1]
    batch = min(a.sibling_batch or a.siblings, a.siblings)
    stamp(f"workload {a.workload}: shared prefix: {P} tokens, {a.siblings} siblings"
          f"{f' in batches of {batch}' if batch < a.siblings else ''}, top-k {a.topk} "
          f"({100*a.topk/P:.1f}%), block {a.block_size}")
    if suffix is not None:
        print(f"per-sibling suffix tokens: {suffix['lengths']}")

    from transformers import DynamicCache

    cache = DynamicCache()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, P, a.chunk):  # chunked prefill, done ONCE for the group
            out = model(input_ids=ids[:, s : s + a.chunk], past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    perf["prefill_s"] = round(time.time() - t0, 2)
    print(f"prefill {perf['prefill_s']:.1f}s")
    first_logits = out.logits[:, -1].clone()  # a copy, so the chunk's full logits can be freed
    del out
    kv_one = cache_storage_bytes(cache)
    perf.update(kv_prefix_gib=round(kv_one / GiB, 3), sibling_batch=batch)

    eos = eos_ids(tok, model)

    def sample(logits):
        logits = logits.float() / a.temperature
        logits[:, eos] = float("-inf")  # keep all siblings decoding for the whole measurement
        return torch.multinomial(torch.softmax(logits, -1), 1)

    tag = a.tag or f"{pathlib.Path(a.model).name}_P{P}_n{a.siblings}_k{a.topk}"
    edge = torch.zeros(P, dtype=torch.bool, device=ids.device)
    edge[: a.edge_tokens] = True
    edge[max(P - a.edge_tokens, 0):] = True
    save_steps = sorted({s % a.steps for s in map(int, a.selection_steps.split(","))}) if a.save_selections else []
    recs = []
    t0 = time.time()
    for lo in range(0, a.siblings, batch):
        sibs = range(lo, min(lo + batch, a.siblings))
        mem_before = torch.cuda.memory_allocated()
        # NOTE: repeat_interleave allocates a physical copy of the prefix KV per sibling (HF caches have no
        # shared-prefix storage); the sibylkv/ reference kernels, by contrast, keep one shared prefix K/V.
        # Earlier batches repeat a copy of the prefill; the last one uses up the prefill itself.
        group_cache = cache if sibs.stop == a.siblings else copy.deepcopy(cache)
        group_cache.batch_repeat_interleave(len(sibs))
        if lo == 0:
            kv_all = cache_storage_bytes(group_cache)
            perf.update(kv_after_repeat_gib=round(kv_all / GiB, 3), kv_copy_factor=round(kv_all / max(kv_one, 1), 2),
                        repeat_alloc_gib=round((torch.cuda.memory_allocated() - mem_before) / GiB, 3))
            stamp(f"KV prefix {perf['kv_prefix_gib']} GiB -> {perf['kv_after_repeat_gib']} GiB after repeat for "
                  f"{len(sibs)} siblings (x{perf['kv_copy_factor']})")
        recs.append(decode_siblings(model, group_cache, P, sibs, a.steps, sample, a.topk, edge,
                                    None if suffix is not None else first_logits, suffix, log=stamp))
        del group_cache
    torch.cuda.synchronize()
    perf.update(decode_s=round(time.time() - t0, 2), decode_ms_per_step=round(1000 * (time.time() - t0) / a.steps, 1))

    rows, idx_by_step = overlap_rows(recs, P, a.block_size, edge)
    for step in sorted({s for s in range(0, a.steps, 16)} | {a.steps - 1}):
        last = [r for r in rows if r["step"] == step]
        mean = lambda key: sum(r[key] for r in last) / len(last)
        print(f"step {step:4d}  distinct={last[0]['n_distinct']}  jaccard tok={mean('jaccard_tok'):.3f} "
              f"blk={mean('jaccard_blk'):.3f}  union_factor={mean('union_factor_blk'):.2f} "
              f"(of {a.siblings}; {mean('union_factor_blk_mid'):.2f} w/o edges)  "
              f"implied_o={mean('implied_overlap_blk'):.3f}  mass@k={mean('prefix_mass_in_topk'):.3f}", flush=True)

    perf.update(run_s=round(time.time() - t_run, 2),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / GiB, 3),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved() / GiB, 3),
                total_gib=round(torch.cuda.get_device_properties(0).total_memory / GiB, 2))
    stamp("perf " + " ".join(f"{k}={v}" for k, v in perf.items()))

    os.makedirs(a.outdir, exist_ok=True)
    csv_path = os.path.join(a.outdir, f"overlap_{tag}.csv")
    texts = tok.batch_decode(torch.cat([r["tokens"] for r in recs]), skip_special_tokens=True)
    if save_steps:
        sel_path = os.path.join(a.outdir, f"overlap_{tag}_selections.pt")
        torch.save(dict(prefix_tokens=P, topk=a.topk, block_size=a.block_size, siblings=a.siblings,
                        workload=a.workload, doc=a.doc, seed=a.seed, model=a.model, steps=save_steps,
                        idx=torch.stack([idx_by_step[s] for s in save_steps])),  # [S,layers,n,k]
                   sel_path + ".tmp")
        os.replace(sel_path + ".tmp", sel_path)
        print(f"wrote {sel_path}")
    # selections and samples first, CSV last: the CSV is what the sweep runner treats as "run complete"
    write_atomic(os.path.join(a.outdir, f"overlap_{tag}_samples.json"),
                 lambda f: json.dump(dict(args=vars(a), prefix_tokens=P, questions=questions,
                                          suffix_tokens=suffix["lengths"] if suffix else None,
                                          perf=perf, samples=texts), f, indent=1))

    def write_csv(f):
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    write_atomic(csv_path, write_csv)
    print(f"wrote {csv_path}")

    try:
        plot(rows, a, P, os.path.join(a.outdir, f"overlap_{tag}.png"))
    except ImportError:
        pass


def plot(rows, a, P, path):
    import matplotlib.pyplot as plt
    import numpy as np

    steps = sorted({r["step"] for r in rows})
    layers = sorted({r["layer"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in [(axes[0], "jaccard_blk", "Pairwise Jaccard (blocks)"),
                           (axes[1], "implied_overlap_blk", "Implied overlap o  (uf = 1+(n-1)(1-o))"),
                           (axes[2], "union_factor_blk", f"Union factor (blocks, n={a.siblings})")]:
        m = np.array([[next(r[key] for r in rows if r["step"] == s and r["layer"] == l) for s in steps]
                      for l in layers])
        ax.fill_between(steps, m.min(0), m.max(0), alpha=0.2, label="layer min-max")
        ax.plot(steps, np.median(m, 0), label="median over layers")
        ax.set_title(title)
        ax.set_xlabel("decode step")
        ax.legend()
    fig.suptitle(f"{a.model}  prefix={P}  top-k={a.topk}  block={a.block_size}  T={a.temperature} (oracle indexer)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)  # in-process sweeps make many of these
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
