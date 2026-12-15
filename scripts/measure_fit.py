"""Does a scheduler option FIT in GPU memory? (Task S2, quant-scheduler plan Step 1)

For each combo (prefix length L, siblings n, precision p) on the GPUs this process sees: prefill a random L-token
shared prefix once (batch 1, chunked SDPA), store it with share_prefix(store=True) (quantized layers really held
as fp8 / packed int4 + scales; --skip-layers stay bf16), then decode n siblings: one --suffix-tokens forward
(sees the whole prefix) and --steps sparse decode steps (--mode, k = --topk-ratio * L, --page, oracle selector).
Any torch.OutOfMemoryError is caught and recorded. One JSON line per combo is appended to --out:

  {prefix_len, siblings, precision, gpus, fits, peak_gib, error}     (the shared format; peak = max over GPUs,
                                                                      null when it did not fit)
  + phase (where it failed: load / prefill / share / decode; done if it fit), prefill_peak_gib, share_peak_gib, decode_peak_gib,
    prefix_store_bytes / prefix_store_gib (the stored prefix, all layers), kv_store, skip_layers, mode, steps, gpu.

--prefill bf16 (default): the prefill is precision-independent (the full bf16 cache exists until share_prefix), so
it runs once per L and its K/V are parked on the CPU and copied back for every (n, p) of that L; each combo's
peak_gib is the max of that prefill peak and its own share/decode peaks.
--prefill quant: quantized precisions prefill with sparse_decode.prefill_quantized (each chunk's K/V quantized
into the store as it is written, so no full bf16 prefix ever exists), once per (L, p); nothing is parked on the
CPU, and every n of that (L, p) decodes over the same stored prefix. bf16 combos still use the bf16 prefill.
Each row records the prefill it used ("prefill": "bf16" | "quant"). Decode uses sparse_decode's fp32 reference attention, whose
per-layer temporaries ([n, Hq, rows, L] fp32, row-chunked to ~1 GiB, plus one layer's prefix in fp32) are the
same for every precision: peaks are an upper bound for a fused kernel.

  python scripts/measure_fit.py --gpus 2 --combos 131072:16:fp8 262144:32:int4_kc --skip-layers 0 1 27
"""
import argparse
import gc
import json
import os
import pathlib
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.quant import PRECISIONS  # noqa: E402
from sibylkv_exp import sparse_decode as sd  # noqa: E402

OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def stamp(msg, t0=time.time()):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
    ap.add_argument("--gpus", type=int, required=True, help="GPUs this job has (checked against device_count)")
    ap.add_argument("--prefix-tokens", type=int, help="one combo: L (with --siblings and --precision)")
    ap.add_argument("--siblings", type=int)
    ap.add_argument("--precision", choices=list(PRECISIONS))
    ap.add_argument("--combos", nargs="+", default=[], metavar="L:n:p", help="several combos, e.g. 65536:16:fp8")
    ap.add_argument("--skip-layers", type=int, nargs="*", default=[0, 1, 27], help="layers kept bf16")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--suffix-tokens", type=int, default=16, help="each sibling's question (one multi-token call)")
    ap.add_argument("--mode", choices=list(sd.MODES), default="topk_blk")
    ap.add_argument("--topk-ratio", type=float, default=1 / 32)
    ap.add_argument("--page", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=4096, help="prefill chunk (tokens)")
    ap.add_argument("--prefill", choices=["bf16", "quant"], default="bf16",
                    help="quant: quantize-as-you-write prefill for non-bf16 precisions (no full bf16 prefix)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default results/scheduler/fit_<gpu>.jsonl")
    a = ap.parse_args(argv)
    single = (a.prefix_tokens, a.siblings, a.precision)
    if any(x is not None for x in single):
        if any(x is None for x in single):
            ap.error("--prefix-tokens, --siblings and --precision go together")
        a.combos = [f"{a.prefix_tokens}:{a.siblings}:{a.precision}"] + a.combos
    if not a.combos:
        ap.error("give --prefix-tokens/--siblings/--precision or --combos")
    try:
        a.combos = [(int(L), int(n), p) for L, n, p in (c.split(":") for c in a.combos)]
    except ValueError:
        ap.error(f"combos are L:n:precision, got {a.combos}")
    bad = [p for _, _, p in a.combos if p not in PRECISIONS]
    if bad:
        ap.error(f"unknown precision {bad}; choose from {PRECISIONS}")
    if a.prefill == "quant":
        bad = sorted({p for _, _, p in a.combos if p != "bf16" and p not in sd.QUANT_PREFILL})
        if bad:
            ap.error(f"--prefill quant supports {sd.QUANT_PREFILL} (and bf16 combos), not {bad}")
        if a.chunk % 128 and any(p == "int4_kc" for _, _, p in a.combos):
            ap.error(f"--prefill quant with int4_kc needs --chunk a multiple of 128 (got {a.chunk})")
    if a.suffix_tokens < 1:
        ap.error("--suffix-tokens must be at least 1")
    return a


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def gpu_slug(name):
    """'NVIDIA RTX A5000' -> 'a5000'; 'cpu' -> 'cpu'."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w and w not in ("nvidia", "rtx", "geforce", "tesla")]
    return "_".join(words) or "gpu"


def reset_peaks():
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def peak_gib():
    return round(max((torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())), default=0)
                 / 2**30, 2)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(name, gpus):
    from transformers import AutoModelForCausalLM

    sd.register()
    kw = dict(dtype=torch.bfloat16 if gpus else torch.float32, attn_implementation="sibyl_sparse")
    if gpus:
        kw["device_map"] = "auto"            # split over every visible GPU
    return AutoModelForCausalLM.from_pretrained(name, **kw).eval()


def in_device(model):
    return model.get_input_embeddings().weight.device


def prefix_ids(model, L, a):
    ids = torch.randint(0, model.config.vocab_size, (1, L), generator=torch.Generator().manual_seed(a.seed))
    return ids.to(in_device(model))


def prefill(model, L, a):
    """Prefill a random L-token prefix; returns its K/V per layer parked on the CPU, with each layer's device."""
    from transformers import DynamicCache

    sd.CTL.reset()
    sd.CTL.selector = None
    ids = prefix_ids(model, L, a)
    cache = DynamicCache()
    with torch.no_grad():
        for s in range(0, L, a.chunk):
            model(input_ids=ids[:, s:s + a.chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    snap = [(layer.keys.to("cpu"), layer.values.to("cpu"), layer.keys.device) for layer in cache.layers]
    del cache, ids
    return snap


def restore(snap):
    from transformers import DynamicCache

    cache = DynamicCache()
    for i, (k, v, dev) in enumerate(snap):
        cache.update(k.to(dev), v.to(dev), i)
    return cache


def decode_siblings(model, P, n, a):
    """n siblings over the stored prefix: one suffix call (dense over the prefix), then a.steps sparse steps."""
    from transformers import DynamicCache

    dev = in_device(model)
    g = torch.Generator().manual_seed(a.seed + 1)
    suf = torch.randint(0, model.config.vocab_size, (n, a.suffix_tokens), generator=g).to(dev)
    pos = (P + torch.arange(a.suffix_tokens)).expand(n, -1).to(dev)
    own = DynamicCache()
    sd.CTL.configure(a.mode, max(1, round(a.topk_ratio * P)), a.page)
    sd.CTL.active = True
    try:
        with torch.no_grad():
            out = model(input_ids=suf, position_ids=pos, past_key_values=own, use_cache=True, logits_to_keep=1)
            for step in range(a.steps):
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                at = torch.full((n, 1), P + a.suffix_tokens + step, device=dev)
                out = model(input_ids=nxt, position_ids=at, past_key_values=own, use_cache=True, logits_to_keep=1)
    finally:
        sd.CTL.active = False
    del own, out


def run_combo(model, snap, prefill_peak, L, n, p, a):
    """One combo from a parked prefill -> (phase it reached or failed in, error or None, per-phase peaks)."""
    phase, err, peaks = "share", None, {}
    try:
        reset_peaks()
        cache = restore(snap)
        sd.CTL.reset()
        sd.CTL.selector = None
        sd.share_prefix(cache, p, skip_layers=a.skip_layers, store=True)
        del cache                                  # quantized layers: the bf16 copies are gone with it
        peaks["share_peak_gib"] = peak_gib()
        peaks["prefix_store_bytes"] = sd.prefix_nbytes()
        phase = "decode"
        reset_peaks()
        decode_siblings(model, L, n, a)
        peaks["decode_peak_gib"] = peak_gib()
        phase = "done"
    except OOM as e:
        err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
    sd.CTL.reset()
    free()
    return phase, err, peaks


def run_quant_group(model, L, p, ns, a):
    """--prefill quant: one quantize-as-you-write prefill of (L, p), shared once, then every n in ns decodes over
    it. -> [(n, phase, error or None, per-phase peaks)]."""
    peaks, phase = {}, "prefill"
    try:
        reset_peaks()
        sd.CTL.reset()
        sd.CTL.selector = None
        cache = sd.prefill_quantized(model, prefix_ids(model, L, a), p, skip_layers=a.skip_layers, chunk=a.chunk)
        peaks["prefill_peak_gib"] = peak_gib()
        phase = "share"
        reset_peaks()
        sd.share_prefix(cache, p, skip_layers=a.skip_layers, store=True)
        del cache
        peaks["share_peak_gib"] = peak_gib()
        peaks["prefix_store_bytes"] = sd.prefix_nbytes()
    except OOM as e:
        err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        sd.CTL.reset()
        free()
        return [(n, phase, err, {}) for n in ns]
    free()
    out = []
    for n in ns:
        err, row = None, dict(peaks)
        try:
            reset_peaks()
            decode_siblings(model, L, n, a)
            row["decode_peak_gib"] = peak_gib()
        except OOM as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        free()
        out.append((n, "done" if err is None else "decode", err, row))
    sd.CTL.reset()
    free()
    return out


def main(argv=None, models=None):
    a = parse_args(argv)
    if a.gpus and a.gpus != torch.cuda.device_count():          # --gpus 0 = run on the CPU
        raise SystemExit(f"--gpus {a.gpus} but torch sees {torch.cuda.device_count()} GPU(s)")
    name = gpu_name()
    out = pathlib.Path(a.out or f"results/scheduler/fit_{gpu_slug(name)}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    def emit(L, n, p, fits, peak, err, phase, extra=None):
        row = dict(prefix_len=L, siblings=n, precision=p, gpus=a.gpus, fits=fits, peak_gib=peak, error=err,
                   phase=phase, kv_store="real", skip_layers=a.skip_layers if p != "bf16" else [], mode=a.mode,
                   topk_ratio=a.topk_ratio, page=a.page, steps=a.steps, suffix_tokens=a.suffix_tokens, gpu=name,
                   model=a.model, prefill=a.prefill if p != "bf16" else "bf16", **(extra or {}))
        if "prefix_store_bytes" in row:
            row["prefix_store_gib"] = round(row["prefix_store_bytes"] / 2**30, 3)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        stamp(f"L={L} n={n} {p}: " + (f"fits, peak {peak} GiB" if fits else f"DOES NOT FIT ({phase}): {err}"))

    models = {} if models is None else models
    try:
        if a.model not in models:
            stamp(f"loading {a.model} on {a.gpus} x {name}")
            models.clear()
            models[a.model] = load_model(a.model, a.gpus)
        model = models[a.model]
    except OOM as e:
        err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        for L, n, p in a.combos:
            emit(L, n, p, False, None, err, "load")
        return rows
    free()

    by_len, quant = {}, {}
    for L, n, p in a.combos:                      # one prefill per prefix length (quant: per (L, p)), first-seen order
        if a.prefill == "quant" and p != "bf16":
            quant.setdefault((L, p), []).append(n)
        else:
            by_len.setdefault(L, []).append((n, p))
    for (L, p), ns in quant.items():
        stamp(f"quantized prefill L={L} {p} for {len(ns)} combo(s)")
        for n, phase, err, peaks in run_quant_group(model, L, p, ns, a):
            fits = err is None
            peak = max(v for k, v in peaks.items() if k.endswith("_gib")) if fits else None
            emit(L, n, p, fits, peak, err, phase, peaks)
    for L, todo in by_len.items():
        stamp(f"prefill L={L} for {len(todo)} combo(s)")
        snap, err = None, None
        try:
            reset_peaks()
            snap = prefill(model, L, a)
            pre = peak_gib()
        except OOM as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        sd.CTL.reset()
        free()
        if snap is None:
            for n, p in todo:
                emit(L, n, p, False, None, err, "prefill")
            continue
        for n, p in todo:
            phase, err, peaks = run_combo(model, snap, pre, L, n, p, a)
            fits = err is None
            peak = max([pre] + [v for k, v in peaks.items() if k.endswith("_gib")]) if fits else None
            emit(L, n, p, fits, peak, err, phase, dict(prefill_peak_gib=pre, **peaks))
        del snap
        free()
    return rows


if __name__ == "__main__":
    main()
