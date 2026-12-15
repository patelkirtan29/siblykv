"""Does sparse decoding over the shared prefix keep the model's answers? (long-context version)

The shared prefix is prefilled ONCE (memory-efficient SDPA) and stored ONCE (sibylkv_exp.sparse_decode);
siblings keep only their own tokens, so 64K-128K prefixes with 32 siblings fit on one GPU. Every
setting below is evaluated against that one prefill:

  dense                                   reference
  topk_tok  x --topk-ratios               own top-k tokens (= SibylKV union-gather output)
  topk_blk  x --topk-ratios x --block-sizes   own blocks (paged)
  union_blk x --topk-ratios x --block-sizes   blocks any sibling picked (what union gather loads)

Tasks:
  needle    --siblings distinct passcodes hidden in the document; sibling i asks for passcode i
            (shared document, different questions). Greedy; correct = answer contains the passcode.
  fidelity  best-of-n siblings decode --steps tokens with dense attention (sampled); each setting, dense
            included as a determinism control (expect KL 0), replays exactly those tokens (teacher forcing):
            KL(dense || sparse), top-1 agreement, NLL change of the sampled token (sampled at --temperature,
            so it is not a KL estimate and can be negative).

Only decode steps are sparse; each sibling's question suffix always sees the whole prefix. Needle siblings
stop at their first EOS: the answer is truncated there and the sibling leaves the shared union.

Both record, from the oracle top-k, block-level overlap (union blocks / blocks per sibling) and tokens
attended. One JSON per run in --outdir.

  python scripts/eval_sparse_decode.py --task needle --model Qwen/Qwen2.5-7B-Instruct-1M --prefix-tokens 65536 \\
      --siblings 32 --topk-ratios 0.03125 0.015625 --block-sizes 64 16
"""
import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sibylkv.quant import PRECISIONS  # noqa: E402
from sibylkv_exp import sparse_decode as sd  # noqa: E402
from sibylkv_exp.workloads import build_suffix_batch, split_shared_prefix  # noqa: E402

NAMES = ("Abigail Ashworth", "Bernard Calloway", "Cecilia Drummond", "Desmond Ellery", "Eleanor Fairbanks",
         "Felix Gainsborough", "Gwendolyn Hartwell", "Horace Ingram", "Isadora Jessup", "Jasper Kingsley",
         "Lavinia Lockhart", "Mortimer Montague", "Nathaniel Northcott", "Octavia Pemberton", "Percival Quinlan",
         "Rosalind Radcliffe", "Sebastian Sinclair", "Theodora Thornbury", "Ulysses Underhill", "Vivienne Vance",
         "Winifred Whitlock", "Xavier Yardley", "Yolanda Zimmerman", "Ambrose Ashby", "Beatrix Blackwood",
         "Cornelius Crane", "Dorothea Dalton", "Edmund Everhart", "Florence Fitzroy", "Gideon Graves",
         "Harriet Holloway", "Ignatius Irving", "Josephine Juniper", "Leopold Langley", "Matilda Merriweather",
         "Neville Nightingale", "Ophelia Oakes", "Peregrine Price", "Quentin Quartermaine", "Rupert Rowe",
         "Sylvia Stanhope", "Tobias Trelawney", "Ursula Upton", "Victor Valentine", "Wilhelmina Wren",
         "Alistair Abbott", "Bettina Barlow", "Clement Carver", "Delphine Darrow", "Erasmus Eastwood",
         "Fiona Fairweather", "Gilbert Goodwin", "Henrietta Hale", "Isaac Ironside", "Juliet Jarvis",
         "Lysander Lowell", "Marigold Marsh", "Norbert Nash", "Odette Orwell", "Phineas Pike",
         "Rosamund Reed", "Silas Snow", "Tabitha Tate", "Wendell West")


def stamp(msg, t0=time.time()):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}", flush=True)


def load_model(name, device_map=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sd.register()
    tok = AutoTokenizer.from_pretrained(name)
    cuda = torch.cuda.is_available()
    kw = dict(dtype=torch.bfloat16 if cuda else torch.float32, attn_implementation="sibyl_sparse")
    if device_map:
        kw["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if not device_map:
        model = model.to("cuda" if cuda else "cpu")
    return tok, model.eval()


def attach_indexer(model, ckpt):
    """Load a trained IndexerStack (scripts/train_indexer.py), put each layer's indexer on that layer's device and
    make it the selector for every sparse mode."""
    from sibylkv_exp.indexer_select import IndexerSelector
    from sibylkv_exp.indexer_train import load_stack

    if not ckpt:
        raise SystemExit("--selector indexer needs --indexer-ckpt")
    stack, meta = load_stack(os.path.expanduser(ckpt))
    layers = model.model.layers
    if len(stack) != len(layers):
        raise SystemExit(f"{ckpt}: {len(stack)} indexers for a {len(layers)}-layer model")
    for idx, layer in zip(stack, layers):
        idx.to(next(layer.parameters()).device).eval()
    stamp(f"indexer selector from {ckpt} ({meta.get('model')}, last eval {meta.get('last_eval', {}).get('window')})")
    sd.CTL.selector = IndexerSelector(stack).attach(model)
    return sd.CTL.selector


def in_device(model):
    return model.get_input_embeddings().weight.device


def chat_ids(tok, content):
    enc = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def eos_ids(tok, model):
    ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    gen = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids += list(gen) if isinstance(gen, (list, tuple)) else [gen]
    return sorted({t for t in ids if isinstance(t, int) and t >= 0})


def settings(a):
    out = [("dense", None, None)] if "dense" in a.modes else []
    for k in a.topk_ratios:
        if "topk_tok" in a.modes:
            out.append(("topk_tok", k, None))
        for b in a.block_sizes:
            out += [(m, k, b) for m in ("topk_blk", "union_blk") if m in a.modes]
            if "shared_blk" in a.modes:                     # one setting per bonus: "shared_blk~0.3"
                out += [(f"shared_blk~{s}", k, b) for s in a.share_bonuses]
    return out


def label(mode, k, b):
    return mode if k is None else f"{mode}@k{k}" + (f"_b{b}" if b else "")


def prefill_shared(model, ids, chunk, kv_precision="bf16", kv_skip_layers=(), kv_keep_keys=False, kv_store="fake",
                   kv_prefill="bf16"):
    """Prefill the shared prefix once (batch 1, SDPA) and store its K/V once. Returns last logits [1, V].
    kv_store "real" keeps quantized layers in fp8 / packed int4 (share_prefix(store=True)); "fake" keeps the
    quantize-dequantized values in the cache dtype. Both give the same decode outputs.
    kv_prefill "quant" (real store only) quantizes each chunk's K/V as it is written (sd.prefill_quantized), so no
    full bf16 prefix exists; later chunks attend to the quantized earlier prefix, so outputs differ slightly."""
    from transformers import DynamicCache

    sd.CTL.reset()
    if sd.CTL.selector is not None:
        sd.CTL.selector.reset()                   # the indexer keys are rebuilt from this prefill
    if kv_prefill == "quant":
        if kv_store != "real":
            raise ValueError("kv_prefill 'quant' needs kv_store 'real'")
        cache = sd.prefill_quantized(model, ids, kv_precision, skip_layers=kv_skip_layers, chunk=chunk,
                                     keep_keys=kv_keep_keys)
        logits = cache.last_logits
        sd.share_prefix(cache, kv_precision, skip_layers=kv_skip_layers, keep_keys=kv_keep_keys, store=True)
        return logits
    cache = DynamicCache()
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, s: s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    sd.share_prefix(cache, kv_precision, skip_layers=kv_skip_layers, keep_keys=kv_keep_keys,
                    store=kv_store == "real")
    return out.logits[:, -1].float().clone()


def configure(mode, k, b, P):
    topk = max(1, round(k * P)) if k else P
    base, _, bonus = mode.partition("~")                    # "shared_blk~0.3" -> shared_blk, bonus 0.3
    sd.CTL.configure(base, topk, b or 64, float(bonus) if bonus else 0.0)
    sd.CTL.active = True
    return topk


def summarize_log():
    log = [l for l in sd.CTL.log]
    if not log:
        return {}
    mean = lambda key: sum(l[key] for l in log) / len(log)
    bps = mean("blocks_per_sibling")
    return dict(prefix_tokens_attended=mean("attended"), union_tokens_attended=mean("union_tokens"),
                blocks_per_sibling=bps, union_blocks=mean("union_blocks"),
                union_factor_blk=mean("union_blocks") / max(bps, 1e-9))


# ---------------------------------------------------------------- needle task

def needle_document(tok, doc_text, n, prefix_tokens, seed, decoys=False):
    """Truncate the document to about prefix_tokens tokens and hide n passcode sentences in it at
    random line breaks. With decoys, every real name also gets a decoy passcode for a person with the
    same first name and another surname, so the right line must be told apart from a near miss.
    Returns (text, [(name, code)])."""
    rng = random.Random(seed)
    names = rng.sample(NAMES, n)
    codes = [str(rng.randrange(100000, 999999)) for _ in range(n)]
    lines = [(name, code) for name, code in zip(names, codes)]
    if decoys:
        surnames = sorted({x.split()[1] for x in NAMES} - {x.split()[1] for x in names})
        for name in names:
            lines.append((f"{name.split()[0]} {rng.choice(surnames)}", str(rng.randrange(100000, 999999))))
    ids = tok(doc_text, add_special_tokens=False).input_ids[: max(prefix_tokens - 20 * len(lines), 256)]
    paras = tok.decode(ids).split("\n")
    slots = rng.sample(range(1, len(paras)), min(len(lines), len(paras) - 1))
    for (name, code), at in sorted(zip(lines, slots), key=lambda t: -t[1]):
        paras.insert(at, f"The secret passcode of {name} is {code}.")
    return "\n".join(paras), list(zip(names, codes))


def run_needle(tok, model, a):
    from transformers import DynamicCache

    hard = a.needle_style == "hard"
    doc_text, pairs = needle_document(tok, pathlib.Path(a.doc).read_text(encoding="utf-8", errors="ignore"),
                                      a.siblings, a.prefix_tokens, a.seed, decoys=hard)
    ask = ("Reply in exactly this form: The passcode of <full name> is <number>." if hard
           else "Answer with the number only.")
    prompts = [chat_ids(tok, f"<document>\n{doc_text}\n</document>\n\nWhat is the secret passcode of {name}? {ask}")
               for name, _ in pairs]
    prefix_ids, suffixes = split_shared_prefix(prompts)
    P = len(prefix_ids)
    suf = build_suffix_batch(suffixes, tok.pad_token_id if tok.pad_token_id is not None else 0, P)
    dev = in_device(model)
    stamp(f"needle: prefix {P} tokens, {a.siblings} siblings, suffix up to {max(suf['lengths'])} tokens")
    t0 = time.time()
    prefill_shared(model, torch.tensor([prefix_ids], device=dev), a.chunk, a.kv_precision, a.kv_skip_layers, a.kv_keep_keys,
                   a.kv_store, a.kv_prefill)
    prefill_s = time.time() - t0
    stamp(f"prefill {prefill_s:.1f}s")
    eos = set(eos_ids(tok, model))
    t = lambda key: torch.tensor(suf[key], device=dev)
    res = {}
    for mode, k, b in settings(a):
        topk = configure(mode, k, b, P)
        own = DynamicCache()
        mask, pos = t("attention_mask"), t("lengths") + P
        eos_t = torch.tensor(sorted(eos), device=dev)
        live = torch.ones(a.siblings, dtype=torch.bool, device=dev)
        gen = []
        with torch.no_grad():
            out = model(input_ids=t("input_ids"), attention_mask=mask, position_ids=t("position_ids"),
                        past_key_values=own, use_cache=True)
            for step in range(a.answer_tokens):
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                gen.append(nxt)
                live &= ~torch.isin(nxt[:, 0], eos_t)
                if not live.any():
                    break
                sd.CTL.row_valid = live.clone()       # finished siblings leave the union and the stats
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                out = model(input_ids=nxt, attention_mask=mask, position_ids=(pos + step)[:, None],
                            past_key_values=own, use_cache=True)
        sd.CTL.active, sd.CTL.row_valid = False, None

        def answer(row):
            cut = next((i for i, x in enumerate(row) if x in eos), len(row))
            return tok.decode(row[:cut], skip_special_tokens=True).strip()

        answers = [answer(row) for row in torch.cat(gen, 1).tolist()]
        correct = [code in ans for ans, (_, code) in zip(answers, pairs)]
        res[label(mode, k, b)] = dict(mode=mode, topk_ratio=k, topk=topk, block_size=b,
                                      accuracy=sum(correct) / len(correct), correct=correct, answers=answers,
                                      **(summarize_log() or dict(prefix_tokens_attended=P)))
        r = res[label(mode, k, b)]
        stamp(f"{label(mode, k, b):24s} accuracy {r['accuracy']:.3f}  attended/sibling "
              f"{r['prefix_tokens_attended']:.0f} of {P}"
              + (f"  union factor {r['union_factor_blk']:.2f}" if "union_factor_blk" in r else ""))
        del own
    return dict(prefix_len=P, needles=pairs, prefill_s=round(prefill_s, 1), settings=res)


# ---------------------------------------------------------------- fidelity task

def run_fidelity(tok, model, a):
    from transformers import DynamicCache

    doc_ids = tok(pathlib.Path(a.doc).read_text(encoding="utf-8", errors="ignore"),
                  add_special_tokens=False).input_ids[: a.prefix_tokens]
    ids = chat_ids(tok, f"<document>\n{tok.decode(doc_ids)}\n</document>\n\n{a.question}")
    P = len(ids)
    dev = in_device(model)
    stamp(f"fidelity: prefix {P} tokens, {a.siblings} siblings, {a.steps} steps")
    t0 = time.time()
    first = prefill_shared(model, torch.tensor([ids], device=dev), a.chunk, a.kv_precision, a.kv_skip_layers, a.kv_keep_keys,
                   a.kv_store, a.kv_prefill)
    prefill_s = time.time() - t0
    eos = eos_ids(tok, model)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)

    def sample(logits):
        logits = logits.float().cpu() / a.temperature
        logits[:, eos] = float("-inf")
        return torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).to(dev)

    def decode(feed):
        """Run the siblings over `steps` decode positions. feed(step, logp) -> next input ids [n, 1]."""
        own = DynamicCache()
        nxt, out_lp = feed(-1, None), []
        with torch.no_grad():
            for step in range(a.steps):
                pos = torch.full((a.siblings, 1), P + step, device=dev)
                lp = torch.log_softmax(model(input_ids=nxt, position_ids=pos, past_key_values=own,
                                             use_cache=True).logits[:, -1].float(), -1)
                out_lp.append(lp.cpu())
                nxt = feed(step, lp)
        return out_lp

    tokens = []

    def sampled(step, lp):
        tokens.append(sample(first.expand(a.siblings, -1) if lp is None else lp))
        return tokens[-1]

    sd.CTL.configure("dense", P, 64)
    sd.CTL.active = False
    dense_lp = [lp.half() for lp in decode(sampled)]
    saved_pages = {}
    res = {}
    for mode, k, b in settings(a):   # dense too: a replay of the dense run, expected KL 0, top-1 1
        topk = configure(mode, k, b, P)
        sd.CTL.save_pages = a.save_pages and mode.partition("~")[0] in ("topk_blk", "shared_blk")
        lps = decode(lambda step, lp: tokens[step + 1])
        sd.CTL.active = False
        if sd.CTL.save_pages:
            keep = [s_ for s_ in (0, 32, 64, a.steps - 1) if s_ < a.steps]
            saved_pages[label(mode, k, b)] = dict(page=b, prefix_len=P, topk=topk, steps=keep,
                                                  pages=sd.collect_pages(model.config.num_hidden_layers)[keep])
            sd.CTL.save_pages = False
        kl, agree, dnll = [], [], []
        for step, lp in enumerate(lps):
            ref = dense_lp[step].float()
            kl.append((ref.exp() * (ref - lp)).sum(-1))
            agree.append((ref.argmax(-1) == lp.argmax(-1)).float())
            tgt = tokens[step + 1].cpu()
            dnll.append(ref.gather(1, tgt).squeeze(1) - lp.gather(1, tgt).squeeze(1))
        kl, agree, dnll = torch.stack(kl), torch.stack(agree), torch.stack(dnll)    # [steps, n]
        r = res[label(mode, k, b)] = dict(mode=mode, topk_ratio=k, topk=topk, block_size=b,
                                          kl_mean=kl.mean().item(), kl_p95=kl.flatten().quantile(0.95).item(),
                                          top1_agreement=agree.mean().item(), delta_nll_mean=dnll.mean().item(),
                                          kl_by_step=kl.mean(1).tolist(),
                                          **(summarize_log() or dict(prefix_tokens_attended=P)))
        stamp(f"{label(mode, k, b):24s} KL {r['kl_mean']:.4f} (p95 {r['kl_p95']:.4f})  top-1 "
              f"{r['top1_agreement']:.3f}  dNLL {r['delta_nll_mean']:+.4f}  attended {r['prefix_tokens_attended']:.0f}"
              f" of {P}" + (f"  union factor {r['union_factor_blk']:.2f}" if "union_factor_blk" in r else ""))
    out = dict(prefix_len=P, prefill_s=round(prefill_s, 1), settings=res)
    if saved_pages:
        out["_pages"] = saved_pages     # written next to the JSON by main(), not into it
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["needle", "fidelity"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device-map", default=None, help="'auto' splits the model across all visible GPUs")
    ap.add_argument("--doc", default="data/docs/pride_and_prejudice.txt")
    ap.add_argument("--question", default="Summarize this document in detail. Cite specific passages, names and details.")
    ap.add_argument("--prefix-tokens", type=int, default=16384)
    ap.add_argument("--siblings", type=int, default=8)
    ap.add_argument("--steps", type=int, default=64, help="fidelity: decode steps compared")
    ap.add_argument("--answer-tokens", type=int, default=12, help="needle: greedy tokens per answer")
    ap.add_argument("--save-pages", action="store_true",
                    help="fidelity: save each topk_blk setting's own top-k pages per layer and sibling at decode steps "
                         "0, 32, 64 and the last, to <tag>_pages.pt (for scripts/bench_kernels.py --replay)")
    ap.add_argument("--needle-style", choices=["easy", "hard"], default="easy",
                    help="hard: a same-first-name decoy per passcode, and answers start with a sentence so every "
                         "digit is produced by a sparse decode step")
    ap.add_argument("--topk-ratios", type=float, nargs="+", default=[0.03125])
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[64])
    ap.add_argument("--modes", nargs="+", default=["dense", "topk_tok", "topk_blk", "union_blk"],
                    help="add shared_blk (Task 8) to also run it at each --share-bonuses value")
    ap.add_argument("--share-bonuses", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--chunk", type=int, default=4096, help="prefill chunk (tokens)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selector", choices=["oracle", "indexer"], default="oracle",
                    help="indexer: pick prefix tokens with a trained lightning indexer (--indexer-ckpt)")
    ap.add_argument("--indexer-ckpt", default=None, help="checkpoint from scripts/train_indexer.py")
    ap.add_argument("--kv-precision", choices=list(PRECISIONS), default="bf16",
                    help="store the shared prefix KV fake-quantized to this precision (accuracy measurement)")
    ap.add_argument("--kv-skip-layers", type=int, nargs="*", default=[],
                    help="layers kept in full precision when --kv-precision is not bf16 (e.g. 0 1 27)")
    ap.add_argument("--kv-keep-keys", action="store_true", help="quantize only the values")
    ap.add_argument("--kv-store", choices=["fake", "real"], default="fake",
                    help="real: keep quantized prefix layers as fp8 / packed int4 + scales (memory actually saved; "
                         "same outputs as fake)")
    ap.add_argument("--kv-prefill", choices=["bf16", "quant"], default="bf16",
                    help="quant: quantize each prefill chunk's K/V into the real store as it is written (no full bf16 "
                         "prefix ever exists; later chunks attend to the quantized earlier prefix). Needs --kv-store "
                         f"real and --kv-precision in {sd.QUANT_PREFILL}")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="results/sparse_decode")
    a = ap.parse_args(argv)
    if a.kv_prefill == "quant" and (a.kv_store != "real" or a.kv_precision not in sd.QUANT_PREFILL):
        ap.error(f"--kv-prefill quant needs --kv-store real and --kv-precision in {sd.QUANT_PREFILL} "
                 f"(got --kv-store {a.kv_store} --kv-precision {a.kv_precision})")
    if a.kv_prefill == "quant" and a.kv_precision == "int4_kc" and a.chunk % 128:
        ap.error(f"--kv-prefill quant with int4_kc needs --chunk a multiple of 128 (got {a.chunk})")
    return a


def run_key(a):
    """The settings that identify a run (hashed into its tag); options at their defaults are left out so older
    runs keep their tags."""
    skip = {"outdir", "tag", "device_map"} | ({"selector", "indexer_ckpt"} if a.selector == "oracle" else set())
    if "shared_blk" not in a.modes:
        skip.add("share_bonuses")                           # runs without shared_blk keep their old tags
    if a.kv_precision == "bf16":
        skip.add("kv_precision")                            # bf16 runs keep their old tags
    if not a.kv_skip_layers:
        skip.add("kv_skip_layers")                          # runs without these options keep their tags
    if not a.kv_keep_keys:
        skip.add("kv_keep_keys")
    if a.kv_store == "fake":
        skip.add("kv_store")
    if a.kv_prefill == "bf16":
        skip.add("kv_prefill")                              # runs without quantized prefill keep their tags
    return {k: v for k, v in sorted(vars(a).items()) if k not in skip}   # oracle runs keep their old tags


def main(argv=None, models=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    key = run_key(a)
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    tag = a.tag or (f"{a.task}_{pathlib.Path(a.model).name}_{pathlib.Path(a.doc).stem}_p{a.prefix_tokens}"
                    f"_n{a.siblings}_s{a.seed}_{digest}")
    path = pathlib.Path(a.outdir) / f"{tag}.json"
    if path.exists():
        done = json.loads(path.read_text())
        if {k: v for k, v in sorted(done["args"].items()) if k in key} == key:
            stamp(f"already done with these settings, skipping: {path}")
            return done
    models = {} if models is None else models
    if a.model not in models:
        models.clear()
        stamp(f"loading {a.model} (device_map={a.device_map})")
        models[a.model] = load_model(a.model, a.device_map)
    tok, model = models[a.model]
    selector = attach_indexer(model, a.indexer_ckpt) if a.selector == "indexer" else None
    for i in range(torch.cuda.device_count()):            # every GPU: peak_gib is the max over all of them
        torch.cuda.reset_peak_memory_stats(i)
    t0 = time.time()
    try:
        out = (run_needle if a.task == "needle" else run_fidelity)(tok, model, a)
    finally:
        if selector is not None:
            selector.detach()
        sd.CTL.selector = None
    pages = out.pop("_pages", None)
    prefix_bytes = sd.prefix_nbytes()
    sd.CTL.reset()
    out.update(args=vars(a), run_s=round(time.time() - t0, 1), kv_store=a.kv_store, kv_prefill=a.kv_prefill,
               prefix_store_gib=round(prefix_bytes / 2**30, 3),
               gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
               peak_gib=round(max((torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())),
                                  default=0) / 2**30, 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)
    if pages:
        torch.save(pages, path.with_name(path.stem + "_pages.pt"))
    stamp(f"wrote {path} (peak {out['peak_gib']} GiB)")
    return out


if __name__ == "__main__":
    main()
