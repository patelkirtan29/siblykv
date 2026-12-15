"""Quantize-as-you-write prefill (sparse_decode.prefill_quantized).

Each prefill chunk's K/V go straight into the QuantKV store, so no layer outside skip_layers ever keeps a
full-precision copy of the prefix. Later chunks attend to the dequantized earlier prefix plus their own
(unquantized) K/V; the stored layout is exactly share_prefix(store=True)'s, so decode is unchanged."""
import importlib.util
import json
import pathlib

import pytest
import torch
import transformers

from sibylkv_exp import sparse_decode as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
P, N = 300, 3                     # 300 = 2 * 128 + 44: a ragged last int4_kc key group
QUANT = ("fp8", "int4_kc")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(layers=3, device="cpu"):
    """Tiny Llama with head_dim 32 (int4 groups of 32 must divide head_dim)."""
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()
    return m.to(device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)


def _ids(device="cpu", p=P):
    return torch.randint(0, 97, (1, p), generator=torch.Generator().manual_seed(1)).to(device)


def _bf16_cache(model, ids, chunk=128):
    cache = transformers.DynamicCache()
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, out.logits[:, -1].float()


def _decode_logits(model, device="cpu"):
    """Logits of N siblings (suffix call + one decode step) over whatever prefix CTL holds."""
    lens = [5, 3, 4]
    suf = torch.randint(1, 97, (N, 5), generator=torch.Generator().manual_seed(2)).to(device)
    mask = torch.tensor([[0] * (5 - n) + [1] * n for n in lens], device=device)
    pos = torch.tensor([[P] * (5 - n) + list(range(P, P + n)) for n in lens], device=device)
    step = torch.randint(1, 97, (N, 1), generator=torch.Generator().manual_seed(3)).to(device)
    sd.CTL.configure("dense", 20, 16)
    sd.CTL.active = True
    own = transformers.DynamicCache()
    with torch.no_grad():
        a = model(input_ids=suf, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True).logits
        m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long, device=device)], 1)
        b = model(input_ids=step, attention_mask=m, position_ids=(torch.tensor(lens, device=device) + P)[:, None],
                  past_key_values=own, use_cache=True).logits
    sd.CTL.active = False
    return torch.cat([a[:, -1], b[:, -1]]).float()


def _stored(skip, precision):
    """Snapshot of CTL.prefix_kv as plain tensors (QuantKV -> (kind, data, scale))."""
    out = []
    for kv in sd.CTL.prefix_kv:
        out.append(tuple((t.kind, t.data.clone(), t.scale.clone()) if isinstance(t, sd.QuantKV) else t.clone()
                         for t in kv))
    return out


def _same(a, b):
    if isinstance(a, tuple):
        return a[0] == b[0] and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    return torch.equal(a, b)


# ------------------------------------------------------------------ argument checks


@pytest.mark.parametrize("precision", ["bf16", "fp8_tensor", "nope"])
def test_rejects_precisions_without_a_chunked_store(precision):
    sd.CTL.reset()
    with pytest.raises(ValueError):
        sd.prefill_quantized(_model(), _ids(), precision)


def test_int4_kc_chunk_must_be_a_multiple_of_the_key_group():
    sd.CTL.reset()
    with pytest.raises(ValueError, match="128"):
        sd.prefill_quantized(_model(), _ids(), "int4_kc", chunk=100)
    sd.prefill_quantized(_model(), _ids(), "int4_kc", chunk=256)       # fine
    sd.CTL.reset()


def test_layer_rejects_appending_after_a_ragged_int4_kc_group():
    layer = sd.QuantPrefillLayer("int4_kc")
    layer.update(torch.randn(1, 2, 100, 32), torch.randn(1, 2, 100, 32))
    with pytest.raises(ValueError, match="128"):
        layer.update(torch.randn(1, 2, 28, 32), torch.randn(1, 2, 28, 32))


def test_share_prefix_checks_the_quantized_cache_matches():
    sd.CTL.reset()
    model = _model()
    cache = sd.prefill_quantized(model, _ids(), "fp8", skip_layers=(0,))
    for kw in (dict(precision="int4_kc", skip_layers=(0,), store=True), dict(precision="fp8", skip_layers=(), store=True),
               dict(precision="fp8", skip_layers=(0,), store=False), dict(precision="bf16", store=True)):
        with pytest.raises(ValueError):
            sd.share_prefix(cache, **kw)
    sd.CTL.reset()


# ------------------------------------------------------------------ storage


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", QUANT)
def test_store_bytes_equal_s2_and_no_full_precision_prefix(precision, device, monkeypatch):
    model, ids, skip, chunk = _model(device=device), _ids(device), (1,), 128
    sd.CTL.reset()
    cache, _ = _bf16_cache(model, ids, chunk)
    sd.share_prefix(cache, precision, skip_layers=skip, store=True)
    s2_bytes = sd.prefix_nbytes()
    s2_shapes = [tuple(t.data.shape if isinstance(t, sd.QuantKV) else t.shape for t in kv) for kv in sd.CTL.prefix_kv]
    sd.CTL.reset()

    held = []                                       # longest full-precision K/V any quantized layer keeps
    real_update = sd.QuantPrefillLayer.update

    def spy(self, k, v, *args, **kw):
        out = real_update(self, k, v, *args, **kw)
        if self.quantized:
            held.append(max([t.shape[-2] for t in vars(self).values() if torch.is_tensor(t) and t.dim() == 4] + [0]))
            assert out[0].shape[-2] == self.get_seq_length()        # attention still sees the whole past
        return out

    monkeypatch.setattr(sd.QuantPrefillLayer, "update", spy)
    cache = sd.prefill_quantized(model, ids, precision, skip_layers=skip, chunk=chunk)
    assert len(held) == 2 * 3 and max(held) == 0    # 2 quantized layers x 3 chunks, never a bf16 copy
    assert [l.get_seq_length() for l in cache.layers] == [P] * 3
    assert torch.is_tensor(cache.layers[1].keys) and cache.layers[1].keys.shape[-2] == P     # skip layer: bf16
    sd.share_prefix(cache, precision, skip_layers=skip, store=True)
    assert sd.prefix_nbytes() == s2_bytes
    assert [tuple(t.data.shape if isinstance(t, sd.QuantKV) else t.shape for t in kv) for kv in sd.CTL.prefix_kv] == s2_shapes
    assert sd.CTL.prefix_len == P
    k1 = sd.CTL.prefix_kv[1][0]
    assert torch.is_tensor(k1) and k1.dtype == next(model.parameters()).dtype
    assert all(isinstance(t, sd.QuantKV) for i in (0, 2) for t in sd.CTL.prefix_kv[i])
    for layer in cache.layers:                       # the cache no longer holds the quantized store
        assert getattr(layer, "qk", None) is None and getattr(layer, "qv", None) is None
    sd.CTL.reset()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", QUANT + ("int4",))
def test_single_chunk_equals_share_prefix_store(precision, device):
    """chunk >= P: the one chunk attends to its own unquantized K/V, exactly as a bf16 prefill does, so the
    stored prefix (and the prefill logits) equal bf16 prefill + share_prefix(store=True) bit for bit."""
    model, ids = _model(device=device), _ids(device)
    sd.CTL.reset()
    cache, ref_logits = _bf16_cache(model, ids, chunk=1024)
    sd.share_prefix(cache, precision, store=True)
    ref = _stored((), precision)
    sd.CTL.reset()
    cache = sd.prefill_quantized(model, ids, precision, chunk=1024)
    assert torch.equal(cache.last_logits, ref_logits)
    sd.share_prefix(cache, precision, store=True)
    got = _stored((), precision)
    assert all(_same(a, b) for x, y in zip(got, ref) for a, b in zip(x, y))
    sd.CTL.reset()


@pytest.mark.parametrize("precision", QUANT)
def test_multi_chunk_layer0_and_ragged_groups_equal_whole_prefix_quantize(precision):
    """Layer 0's K/V do not depend on attention, so chunked quantization must reproduce quantizing the whole
    prefix at once: same int4_kc groups (128-aligned chunks), same ragged last group."""
    model, ids = _model(), _ids()
    sd.CTL.reset()
    cache, _ = _bf16_cache(model, ids, 128)
    sd.share_prefix(cache, precision, store=True)
    ref = _stored((), precision)[0]
    sd.CTL.reset()
    sd.share_prefix(sd.prefill_quantized(model, ids, precision, chunk=128), precision, store=True)
    got = _stored((), precision)[0]
    assert _same(got[0], ref[0]) and _same(got[1], ref[1])
    sd.CTL.reset()


def test_skip_layers_before_a_quantized_layer_keep_it_exact():
    """With layers 0 and 1 kept bf16 nothing upstream of layer 2's K/V is quantized: layer 2's store equals S2."""
    model, ids = _model(), _ids()
    sd.CTL.reset()
    cache, _ = _bf16_cache(model, ids, 128)
    sd.share_prefix(cache, "int4_kc", skip_layers=(0, 1), store=True)
    ref = _stored((0, 1), "int4_kc")
    sd.CTL.reset()
    sd.share_prefix(sd.prefill_quantized(model, ids, "int4_kc", skip_layers=(0, 1), chunk=128), "int4_kc",
                    skip_layers=(0, 1), store=True)
    got = _stored((0, 1), "int4_kc")
    assert all(_same(a, b) for x, y in zip(got, ref) for a, b in zip(x, y))
    assert torch.is_tensor(got[0][0]) and torch.is_tensor(got[1][1]) and isinstance(got[2][0], tuple)
    sd.CTL.reset()


# ------------------------------------------------------------------ decode accuracy


# Tolerance: later chunks attend to the quantized earlier prefix, so hidden states (and the K/V stored for layers
# >= 1) drift from the fake-quant path by about one quantization error per layer. Observed max |dlogit| with
# chunk 128 on this tiny fp32 model (logit std 0.23): fp8 real-vs-fake 0.0042 (fake-vs-bf16 0.0035), int4_kc
# 0.018 (fake-vs-bf16 0.011); with chunk 256 it is 0.0012 / 0.0045. The bounds are ~2.3x the observed drift, and
# the second assert asks that it stay the same order as the quantization error itself (observed ratio <= 1.6).
LOGIT_TOL = {"fp8": 0.01, "int4_kc": 0.04}


@pytest.mark.parametrize("precision", QUANT)
def test_decode_after_quant_prefill_is_close_to_fake_quant(precision):
    model, ids = _model(), _ids()
    sd.CTL.reset()
    cache, _ = _bf16_cache(model, ids, 128)
    sd.share_prefix(cache, "bf16")
    exact = _decode_logits(model)
    sd.CTL.reset()
    cache, _ = _bf16_cache(model, ids, 128)
    sd.share_prefix(cache, precision, store=False)
    fake = _decode_logits(model)
    sd.CTL.reset()
    sd.share_prefix(sd.prefill_quantized(model, ids, precision, chunk=128), precision, store=True)
    real = _decode_logits(model)
    sd.CTL.reset()
    assert torch.isfinite(real).all()
    diff = (real - fake).abs().max().item()
    assert diff <= LOGIT_TOL[precision]
    assert diff <= 2 * (fake - exact).abs().max().item() + 1e-6     # same order as the quantization error itself


# ------------------------------------------------------------------ scripts


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_kv_prefill_flag_keeps_old_tags():
    ev = _script("eval_sparse_decode")
    base = ["--task", "needle", "--kv-store", "real", "--kv-precision", "fp8"]
    plain = ev.parse_args(base)
    quant = ev.parse_args(base + ["--kv-prefill", "quant"])
    assert plain.kv_prefill == "bf16" and "kv_prefill" not in ev.run_key(plain)
    assert ev.run_key(quant)["kv_prefill"] == "quant"
    assert ev.run_key(plain) == {k: v for k, v in ev.run_key(quant).items() if k != "kv_prefill"}


@pytest.mark.parametrize("bad", [["--kv-precision", "fp8"], ["--kv-store", "real"],
                                 ["--kv-store", "real", "--kv-precision", "fp8_tensor"]])
def test_eval_kv_prefill_quant_needs_real_store_and_quant_precision(bad, capsys):
    ev = _script("eval_sparse_decode")
    with pytest.raises(SystemExit):
        ev.parse_args(["--task", "needle", "--kv-prefill", "quant"] + bad)
    assert "--kv-prefill quant" in capsys.readouterr().err


def test_eval_prefill_shared_quant():
    ev = _script("eval_sparse_decode")
    model, ids = _model(), _ids()
    ref = ev.prefill_shared(model, ids, 128, "int4_kc", (0,), False, kv_store="real")
    ref_bytes = sd.prefix_nbytes()
    got = ev.prefill_shared(model, ids, 128, "int4_kc", (0,), False, kv_store="real", kv_prefill="quant")
    assert got.shape == ref.shape and torch.isfinite(got).all()
    assert sd.prefix_nbytes() == ref_bytes
    assert torch.is_tensor(sd.CTL.prefix_kv[0][0]) and isinstance(sd.CTL.prefix_kv[1][0], sd.QuantKV)
    sd.CTL.reset()


def test_measure_fit_prefill_quant_rows(tmp_path):
    mf = _script("measure_fit")
    out = tmp_path / "fit.jsonl"
    model = _model()
    mf.main(["--model", "tiny", "--gpus", "0", "--combos", "300:2:fp8", "300:2:bf16", "--steps", "2",
             "--chunk", "128", "--skip-layers", "0", "--out", str(out)], models={"tiny": model})
    rows = mf.main(["--model", "tiny", "--gpus", "0", "--combos", "300:2:fp8", "300:3:fp8", "300:2:int4_kc",
                    "300:2:bf16", "--steps", "2", "--chunk", "128", "--skip-layers", "0", "--prefill", "quant",
                    "--out", str(out)], models={"tiny": model})
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 6 and lines[2:] == rows
    assert [l["prefill"] for l in lines] == ["bf16", "bf16", "quant", "quant", "quant", "bf16"]
    assert [(l["siblings"], l["precision"]) for l in rows] == [(2, "fp8"), (3, "fp8"), (2, "int4_kc"), (2, "bf16")]
    assert all(l["fits"] and l["error"] is None and l["phase"] == "done" for l in lines)
    assert rows[0]["prefix_store_bytes"] == lines[0]["prefix_store_bytes"]        # same store as the bf16 prefill
    assert rows[0]["prefix_store_bytes"] == rows[1]["prefix_store_bytes"]
    assert rows[2]["prefix_store_bytes"] < rows[0]["prefix_store_bytes"]
    assert sd.CTL.prefix_kv is None


def test_measure_fit_prefill_quant_rejects_fp8_tensor():
    mf = _script("measure_fit")
    with pytest.raises(SystemExit):
        mf.parse_args(["--gpus", "0", "--combos", "300:2:fp8_tensor", "--prefill", "quant"])


def test_fit_sbatch_passes_fit_prefill():
    src = (ROOT / "scripts" / "umiacs_fit.sbatch").read_text()
    assert "FIT_PREFILL" in src and "--prefill" in src


@pytest.mark.parametrize("name", ["acc_grid_128k_qp", "acc_grid_256k_qp"])
def test_quant_prefill_grids(name):
    grid = json.loads((ROOT / "configs" / "sparse_eval" / f"{name}.json").read_text())
    ev = _script("eval_sparse_decode")
    run_mod = _script("run_sparse_eval")
    assert grid["runs"]
    for run in grid["runs"]:
        cfg = {**grid["base"], **run}
        a = ev.parse_args(run_mod.argv_of(cfg))
        if a.kv_precision in ("fp8", "int4_kc"):
            assert a.kv_store == "real" and a.kv_prefill == "quant"
        else:
            assert a.kv_prefill == "bf16"
