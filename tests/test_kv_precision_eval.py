"""Task A: the shared prefix KV stored at reduced precision (fake-quant) for accuracy measurement."""
import pytest
import torch
import transformers

from sibylkv_exp import sparse_decode as sd

P, N = 200, 3


def _models():
    """Tiny Llama with head_dim 32 (int4 groups of 32 must divide head_dim)."""
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    ref = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="eager").eval()
    sp = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()
    sp.load_state_dict(ref.state_dict())
    return ref, sp


def _inputs():
    ids = torch.randint(0, 97, (1, P), generator=torch.Generator().manual_seed(1))
    # ragged suffixes, left-padded (pad id 0), as build_suffix_batch lays them out
    lens = [5, 3, 4]
    suf = torch.randint(1, 97, (N, 5), generator=torch.Generator().manual_seed(2))
    mask = torch.tensor([[0] * (5 - n) + [1] * n for n in lens])
    pos = torch.tensor([[P] * (5 - n) + list(range(P, P + n)) for n in lens])
    step = torch.randint(1, 97, (N, 1), generator=torch.Generator().manual_seed(3))
    return ids, suf, mask, pos, step, torch.tensor(lens) + P


def _shared(model, precision=None, zero_head=False):
    """Decode logits with the prefix shared once; precision None = the call as it is today."""
    ids, suf, mask, pos, step, nxt_pos = _inputs()
    sd.CTL.reset()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        if zero_head:
            for layer in cache.layers:
                layer.keys[:, 0, 7].zero_()
                layer.values[:, 0, 7].zero_()
        if precision is None:
            sd.share_prefix(cache)
        else:
            sd.share_prefix(cache, precision=precision)
        kv = [(k.clone(), v.clone()) for k, v in sd.CTL.prefix_kv]
        sd.CTL.configure("dense", P, 16)
        sd.CTL.active = True
        own = transformers.DynamicCache()
        a = model(input_ids=suf, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True).logits
        m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long)], 1)
        b = model(input_ids=step, attention_mask=m, position_ids=nxt_pos[:, None], past_key_values=own,
                  use_cache=True).logits
    sd.CTL.reset()
    return torch.cat([a[:, -1], b[:, -1]]), kv


def test_bf16_precision_is_identity():
    _, sp = _models()
    base, kv0 = _shared(sp)
    out, kv1 = _shared(sp, "bf16")
    assert torch.equal(out, base)
    assert all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(kv0, kv1))


def test_bf16_precision_stores_the_cache_tensors_untouched():
    cache = transformers.DynamicCache()
    k = torch.randn(1, 2, 8, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 8, 32, dtype=torch.bfloat16)
    cache.update(k, v, 0)
    sd.CTL.reset()
    assert sd.share_prefix(cache, "bf16") == 8
    assert sd.CTL.prefix_kv[0][0] is cache.layers[0].keys and sd.CTL.prefix_kv[0][1] is cache.layers[0].values
    sd.CTL.reset()


def test_fp8_int4_change_logits_a_little():
    _, sp = _models()
    base, _ = _shared(sp, "bf16")
    d8 = (_shared(sp, "fp8")[0] - base).abs().max().item()
    d4 = (_shared(sp, "int4")[0] - base).abs().max().item()
    assert 0 < d8 < 1.0 and 0 < d4 < 1.0
    assert d4 > d8


def test_keys_and_values_quantized_separately():
    _, sp = _models()
    _, kv = _shared(sp, "int4")
    _, kv0 = _shared(sp, "bf16")
    from sibylkv.quant import fake_quant
    for (k, v), (k0, v0) in zip(kv, kv0):
        assert torch.equal(k, fake_quant(k0, "int4")) and torch.equal(v, fake_quant(v0, "int4"))


@pytest.mark.parametrize("precision", ["fp8", "int4"])
def test_zero_vector_quantizes_to_zero(precision):
    _, sp = _models()
    out, kv = _shared(sp, precision, zero_head=True)
    assert torch.isfinite(out).all()
    for k, v in kv:
        assert torch.isfinite(k).all() and torch.isfinite(v).all()
        assert (k[:, 0, 7] == 0).all() and (v[:, 0, 7] == 0).all()


def test_unknown_precision_raises():
    cache = transformers.DynamicCache()
    cache.update(torch.randn(1, 2, 4, 32), torch.randn(1, 2, 4, 32), 0)
    with pytest.raises(ValueError):
        sd.share_prefix(cache, "fp4")
    sd.CTL.reset()


def test_skip_layers_and_keep_keys_options():
    """Mixed precision: listed layers stay in full precision, and keep_keys quantizes only the values."""
    import transformers
    from sibylkv.quant import fake_quant_kv
    cache = transformers.DynamicCache()
    g = torch.Generator().manual_seed(0)
    for i in range(3):
        k = torch.randn(1, 2, 64, 32, generator=g) * (50 if i == 2 else 1)
        v = torch.randn(1, 2, 64, 32, generator=g)
        cache.update(k, v, i)
    orig = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    sd.CTL.reset()
    sd.share_prefix(cache, "fp8", skip_layers=(0, 2), keep_keys=True)
    (k0, v0), (k1, v1), (k2, v2) = sd.CTL.prefix_kv
    assert torch.equal(k0, orig[0][0]) and torch.equal(v0, orig[0][1])          # layer 0 skipped
    assert torch.equal(k2, orig[2][0]) and torch.equal(v2, orig[2][1])          # layer 2 skipped
    assert torch.equal(k1, orig[1][0])                                           # keys kept
    assert torch.equal(v1, fake_quant_kv(orig[1][0], orig[1][1], "fp8")[1])     # values quantized
    sd.CTL.reset()
