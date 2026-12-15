"""Task S2: the shared prefix KV stored for real at reduced precision (share_prefix(store=True)).

Stored layers hold fp8 / packed int4 data plus scales and are dequantized per layer when attention uses
them; the dequantized values must equal sibylkv.quant.fake_quant_kv exactly, so decode logits match the
fake-quant path."""
import importlib.util
import json
import pathlib

import pytest
import torch
import transformers

from sibylkv.quant import fake_quant_kv
from sibylkv_exp import sparse_decode as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
P, N = 200, 3
STORED = ("fp8", "fp8_tensor", "int4", "int4_kc")


def _model():
    """Tiny Llama with head_dim 32 (int4 groups of 32 must divide head_dim)."""
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()


def _logits(model, precision, store, mode="dense", skip=(), keep_keys=False):
    ids = torch.randint(0, 97, (1, P), generator=torch.Generator().manual_seed(1))
    lens = [5, 3, 4]
    suf = torch.randint(1, 97, (N, 5), generator=torch.Generator().manual_seed(2))
    mask = torch.tensor([[0] * (5 - n) + [1] * n for n in lens])
    pos = torch.tensor([[P] * (5 - n) + list(range(P, P + n)) for n in lens])
    step = torch.randint(1, 97, (N, 1), generator=torch.Generator().manual_seed(3))
    sd.CTL.reset()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        sd.share_prefix(cache, precision, skip_layers=skip, keep_keys=keep_keys, store=store)
        sd.CTL.configure(mode, 20, 16)
        sd.CTL.active = True
        own = transformers.DynamicCache()
        a = model(input_ids=suf, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True).logits
        m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long)], 1)
        b = model(input_ids=step, attention_mask=m, position_ids=(torch.tensor(lens) + P)[:, None],
                  past_key_values=own, use_cache=True).logits
    sd.CTL.reset()
    return torch.cat([a[:, -1], b[:, -1]])


def _cache(layers=3, p=300, d=32, dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    cache = transformers.DynamicCache()
    for i in range(layers):
        k = (torch.randn(1, 2, p, d, generator=g) * (1 + 10 * (torch.arange(d) % 5 == 0))).to(dtype)
        cache.update(k, torch.randn(1, 2, p, d, generator=g).to(dtype), i)
    return cache


@pytest.mark.parametrize("mode", ["dense", "topk_blk"])
@pytest.mark.parametrize("precision", STORED)
def test_real_store_logits_equal_fake(precision, mode):
    model = _model()
    fake = _logits(model, precision, store=False, mode=mode)
    real = _logits(model, precision, store=True, mode=mode)
    assert (real - fake).abs().max().item() <= 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("precision", STORED)
def test_dequantized_equals_fake_quant_exactly(precision, dtype):
    cache = _cache(dtype=dtype)
    orig = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    sd.CTL.reset()
    sd.share_prefix(cache, precision, store=True)
    for (k, v), (sk, sv) in zip(orig, sd.CTL.prefix_kv):
        fk, fv = fake_quant_kv(k, v, precision)
        assert isinstance(sk, sd.QuantKV) and isinstance(sv, sd.QuantKV)
        assert torch.equal(sk.dequantize(), fk.float()) and torch.equal(sv.dequantize(), fv.float())
    sd.CTL.reset()


def test_dequantize_in_token_chunks_is_exact(monkeypatch):
    """Chunked quantize/dequantize (bounded temporaries) gives the same result as one shot."""
    monkeypatch.setattr(sd, "TOKEN_CHUNK", 128)
    cache = _cache(p=1000)
    orig = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    for prec in ("fp8", "int4_kc", "fp8_tensor"):
        sd.CTL.reset()
        sd.share_prefix(_cache(p=1000), prec, store=True)
        for (k, v), (sk, sv) in zip(orig, sd.CTL.prefix_kv):
            fk, fv = fake_quant_kv(k, v, prec)
            assert torch.equal(sk.dequantize(), fk.float()) and torch.equal(sv.dequantize(), fv.float())
    sd.CTL.reset()


def test_fp8_storage_dtypes_shapes_and_bytes():
    cache = _cache(p=256, d=128)
    bf16_bytes = cache.layers[0].keys.nbytes
    sd.CTL.reset()
    sd.share_prefix(cache, "fp8", store=True)
    k, v = sd.CTL.prefix_kv[0]
    for t in (k, v):
        assert t.data.dtype == torch.float8_e4m3fn and t.data.shape == (1, 2, 256, 128)
        assert t.scale.dtype == torch.float32 and t.scale.shape == (1, 2, 256, 1)
        assert t.nbytes == 2 * 256 * (128 + 4)                         # 132 bytes per token per KV head
        assert 0.5 < t.nbytes / bf16_bytes < 0.52
    sd.CTL.reset()


def test_int4_kc_storage_is_packed():
    cache = _cache(p=300, d=128)
    bf16_bytes = cache.layers[0].keys.nbytes
    sd.CTL.reset()
    sd.share_prefix(cache, "int4_kc", store=True)
    k, v = sd.CTL.prefix_kv[0]
    assert k.data.dtype == torch.uint8 and k.data.shape == (1, 2, 300, 64)        # two 4-bit values per byte
    assert v.data.dtype == torch.uint8 and v.data.shape == (1, 2, 300, 64)
    assert k.scale.dtype == torch.float32 and k.scale.shape == (1, 2, 3, 128)     # per channel per 128 tokens
    assert v.scale.dtype == torch.float32 and v.scale.shape == (1, 2, 300, 4)     # per token per 32 channels
    assert k.nbytes == 2 * (300 * 64 + 3 * 128 * 4) and v.nbytes == 2 * 300 * (64 + 16)
    assert k.nbytes / bf16_bytes < 0.3 and v.nbytes / bf16_bytes < 0.32
    assert sd.prefix_nbytes() < 0.3 * 3 * 2 * bf16_bytes
    sd.CTL.reset()


def test_skip_layers_stay_bf16_and_keep_keys():
    cache = _cache()
    orig = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    sd.CTL.reset()
    sd.share_prefix(cache, "fp8", skip_layers=(0, 2), keep_keys=True, store=True)
    (k0, v0), (k1, v1), (k2, v2) = sd.CTL.prefix_kv
    for (k, v), (ok, ov) in ((sd.CTL.prefix_kv[0], orig[0]), (sd.CTL.prefix_kv[2], orig[2])):
        assert k.dtype == torch.bfloat16 and torch.equal(k, ok) and torch.equal(v, ov)
    assert k1.dtype == torch.bfloat16 and torch.equal(k1, orig[1][0])     # keep_keys: keys untouched
    assert isinstance(v1, sd.QuantKV) and torch.equal(v1.dequantize(), fake_quant_kv(*orig[1], "fp8")[1].float())
    assert sd.CTL.prefix_len == 300
    sd.CTL.reset()


def test_skip_layers_logits_equal_fake():
    model = _model()
    fake = _logits(model, "int4_kc", store=False, skip=(1,))
    real = _logits(model, "int4_kc", store=True, skip=(1,))
    assert (real - fake).abs().max().item() <= 1e-5


def test_store_releases_the_cache_copies_and_bf16_is_identity():
    cache = _cache()
    sd.CTL.reset()
    sd.share_prefix(cache, "fp8", skip_layers=(1,), store=True)
    assert cache.layers[0].keys.numel() == 0 and cache.layers[0].values.numel() == 0    # bf16 originals freed
    assert sd.CTL.prefix_kv[1][0] is cache.layers[1].keys                                # skipped: kept as is
    cache = _cache()
    sd.CTL.reset()
    sd.share_prefix(cache, "bf16", store=True)
    assert sd.CTL.prefix_kv[0][0] is cache.layers[0].keys
    assert sd.prefix_nbytes() == sum(l.keys.nbytes + l.values.nbytes for l in cache.layers)
    sd.CTL.reset()


# ------------------------------------------------------------------ scripts


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_kv_store_flag_keeps_old_tags_and_is_recorded():
    ev = _script("eval_sparse_decode")
    fake = ev.parse_args(["--task", "needle"])
    real = ev.parse_args(["--task", "needle", "--kv-store", "real"])
    assert fake.kv_store == "fake" and "kv_store" not in ev.run_key(fake)
    assert ev.run_key(real)["kv_store"] == "real"
    assert ev.run_key(fake) == {k: v for k, v in ev.run_key(real).items() if k != "kv_store"}


def test_eval_prefill_shared_real_store():
    ev = _script("eval_sparse_decode")
    model = _model()
    ids = torch.randint(0, 97, (1, 150), generator=torch.Generator().manual_seed(1))
    ev.prefill_shared(model, ids, 64, "fp8", (0,), False, kv_store="real")
    assert torch.is_tensor(sd.CTL.prefix_kv[0][0]) and isinstance(sd.CTL.prefix_kv[1][0], sd.QuantKV)
    ev.prefill_shared(model, ids, 64, "fp8", (0,), False)
    assert torch.is_tensor(sd.CTL.prefix_kv[1][0])
    sd.CTL.reset()


def test_measure_fit_writes_one_json_line_per_combo(tmp_path):
    mf = _script("measure_fit")
    out = tmp_path / "fit_cpu.jsonl"
    model = _model()
    rows = mf.main(["--model", "tiny", "--gpus", "0", "--prefix-tokens", "300", "--siblings", "3",
                    "--precision", "int4_kc", "--skip-layers", "0", "--steps", "4", "--suffix-tokens", "5",
                    "--chunk", "128", "--out", str(out)], models={"tiny": model})
    mf.main(["--model", "tiny", "--gpus", "0", "--combos", "200:2:fp8", "300:4:bf16", "--steps", "2",
             "--out", str(out)], models={"tiny": model})
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 3 and lines[0] == rows[0]
    first = lines[0]
    assert {"prefix_len", "siblings", "precision", "gpus", "fits", "peak_gib", "error"} <= set(first)
    assert first["prefix_len"] == 300 and first["siblings"] == 3 and first["precision"] == "int4_kc"
    assert first["gpus"] == 0 and first["fits"] is True and first["error"] is None
    assert isinstance(first["peak_gib"], float) and first["kv_store"] == "real"
    assert first["prefix_store_bytes"] < 0.7 * lines[2]["prefix_store_bytes"]    # layer 1 int4, layer 0 kept
    assert [(l["prefix_len"], l["siblings"], l["precision"]) for l in lines[1:]] == [(200, 2, "fp8"), (300, 4, "bf16")]
    assert sd.CTL.prefix_kv is None


def test_measure_fit_records_oom_and_continues(tmp_path, monkeypatch):
    mf = _script("measure_fit")
    out = tmp_path / "fit.jsonl"
    real_decode = mf.decode_siblings

    def boom(model, P, n, a):
        if n == 3:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_decode(model, P, n, a)

    monkeypatch.setattr(mf, "decode_siblings", boom)
    rows = mf.main(["--model", "tiny", "--gpus", "0", "--combos", "200:3:fp8", "200:2:fp8", "--steps", "2",
                    "--out", str(out)], models={"tiny": _model()})
    assert rows[0]["fits"] is False and rows[0]["peak_gib"] is None and "out of memory" in rows[0]["error"]
    assert rows[0]["phase"] == "decode"
    assert rows[1]["fits"] is True and rows[1]["error"] is None
    assert len(out.read_text().splitlines()) == 2


def test_measure_fit_checks_gpu_count(tmp_path):
    mf = _script("measure_fit")
    with pytest.raises(SystemExit):
        mf.main(["--model", "tiny", "--gpus", str(torch.cuda.device_count() + 1), "--prefix-tokens", "100", "--siblings", "2",
                 "--precision", "bf16", "--out", str(tmp_path / "x.jsonl")], models={"tiny": _model()})


def test_fit_sbatch_exists_and_runs_measure_fit():
    src = (ROOT / "scripts" / "umiacs_fit.sbatch").read_text()
    assert "scripts/measure_fit.py" in src and "--combos" in src and "--gpus" in src
