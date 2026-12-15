"""KV quantization arms that treat keys and values differently: fp8_tensor (one scale per layer tensor) and
int4_kc (KIVI-style: keys per channel over token groups, values per token over channel groups)."""
import pathlib

import pytest
import torch
import transformers

from sibylkv.quant import EFFECTIVE_BITS, INT4_KC_KEY_GROUP, PRECISIONS, fake_quant, fake_quant_kv
from sibylkv_exp import sparse_decode as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_new_arms_listed_and_old_ones_unchanged():
    assert PRECISIONS[:3] == ("bf16", "fp8", "int4")
    assert "fp8_tensor" in PRECISIONS and "int4_kc" in PRECISIONS
    assert EFFECTIVE_BITS["bf16"] == 16.0 and EFFECTIVE_BITS["fp8"] == 8.25 and EFFECTIVE_BITS["int4"] == 4.5
    assert EFFECTIVE_BITS["fp8_tensor"] == 8.0
    G = INT4_KC_KEY_GROUP
    assert G == 128
    assert EFFECTIVE_BITS["int4_kc"] == ((4 + 16 / G) + (4 + 16 / 32)) / 2 == 4.3125


def test_fp8_tensor_uses_one_scale():
    """An outlier in one token changes every token's rounding under fp8_tensor, but not under per-vector fp8."""
    torch.manual_seed(0)
    x = torch.randn(1, 2, 16, 32)
    y = x.clone()
    y[0, 1, 5, 3] = 1000.0
    a, b = fake_quant(x, "fp8_tensor"), fake_quant(y, "fp8_tensor")
    other = torch.ones(16, dtype=torch.bool)
    other[5] = False
    assert not torch.equal(a[0, 0], b[0, 0])                   # other head changed
    assert not torch.equal(a[0, 1, other], b[0, 1, other])     # other tokens changed
    pa, pb = fake_quant(x, "fp8"), fake_quant(y, "fp8")
    assert torch.equal(pa[0, 0], pb[0, 0]) and torch.equal(pa[0, 1, other], pb[0, 1, other])
    # exactly one scale: max|x| maps onto 448 and is reproduced exactly
    s = y.abs().max() / 448.0
    assert torch.allclose(b, ((y / s).to(torch.float8_e4m3fn).float() * s))
    # through fake_quant_kv too, separately for K and V
    kq, vq = fake_quant_kv(y, x, "fp8_tensor")
    assert torch.equal(kq, b) and torch.equal(vq, a)


def test_int4_kc_keys_exact_for_channel_constant_groups():
    """Each channel is constant over the tokens of a group (P=300: groups 128, 128, partial 44)."""
    torch.manual_seed(1)
    hk, p, d, G = 2, 300, 64, INT4_KC_KEY_GROUP
    k = torch.empty(1, hk, p, d)
    for s in range(0, p, G):
        k[:, :, s:s + G] = torch.randn(1, hk, 1, d) * torch.rand(1, hk, 1, d) * 5
    v = torch.randn(1, hk, p, d)
    kq, _ = fake_quant_kv(k, v, "int4_kc")
    assert torch.allclose(kq, k, rtol=0, atol=1e-6)
    assert not torch.allclose(fake_quant(k, "int4"), k, rtol=0, atol=1e-3)


def test_int4_kc_values_equal_plain_int4():
    torch.manual_seed(2)
    k, v = torch.randn(1, 2, 200, 64), torch.randn(1, 2, 200, 64)
    _, vq = fake_quant_kv(k, v, "int4_kc")
    assert torch.equal(vq, fake_quant(v, "int4"))


def test_int4_kc_key_rounding_matches_definition():
    """Scale = max|x| over (group of G tokens, one channel) / 7; round; clamp [-8, 7]."""
    torch.manual_seed(3)
    k, v = torch.randn(1, 1, 130, 8), torch.randn(1, 1, 130, 32)
    kq, _ = fake_quant_kv(k, v, "int4_kc")
    for s in (0, 128):
        g = k[..., s:s + 128, :]
        sc = g.abs().amax(-2, keepdim=True) / 7
        assert torch.allclose(kq[..., s:s + 128, :], (g / sc).round().clamp(-8, 7) * sc)


@pytest.mark.parametrize("precision", ["fp8", "int4", "fp8_tensor", "int4_kc", "bf16"])
def test_zero_tensors_stay_zero(precision):
    z = torch.zeros(1, 2, 150, 64)
    kq, vq = fake_quant_kv(z, z.clone(), precision)
    assert torch.equal(kq, z) and torch.equal(vq, z)
    assert torch.isfinite(kq).all() and torch.isfinite(vq).all()


def test_fake_quant_rejects_int4_kc_without_kv_split():
    with pytest.raises(ValueError, match="fake_quant_kv"):
        fake_quant(torch.randn(1, 2, 4, 32), "int4_kc")


def test_dtype_preserved():
    k = torch.randn(1, 2, 40, 64, dtype=torch.bfloat16)
    for p in PRECISIONS:
        kq, vq = fake_quant_kv(k, k, p)
        assert kq.dtype == vq.dtype == torch.bfloat16 and kq.shape == k.shape


def test_error_ordering_outlier_key_channels():
    """A few large-magnitude key channels (as in KIVI/KVQuant): per-channel int4 keys beat per-token int4."""
    g = torch.Generator().manual_seed(4)
    k = torch.randn(1, 4, 512, 128, generator=g)
    k[..., [3, 17, 70, 101]] *= 20.0
    v = torch.randn(1, 4, 512, 128, generator=g)
    kq_kc, vq_kc = fake_quant_kv(k, v, "int4_kc")
    kq_tok, vq_tok = fake_quant_kv(k, v, "int4")
    ek_kc, ek_tok = _rel_err(kq_kc, k), _rel_err(kq_tok, k)
    print(f"key rel err int4_kc={ek_kc:.4f} int4={ek_tok:.4f}; "
          f"value rel err int4_kc={_rel_err(vq_kc, v):.4f} int4={_rel_err(vq_tok, v):.4f}")
    assert ek_kc < ek_tok
    assert _rel_err(vq_kc, v) == _rel_err(vq_tok, v)


class _Layer:
    def __init__(self, k, v):
        self.keys, self.values = k, v


class _Cache:
    def __init__(self, layers):
        self.layers = layers


def test_share_prefix_bf16_identity_and_new_arms():
    torch.manual_seed(5)
    kv = [(torch.randn(1, 2, 150, 32, dtype=torch.bfloat16), torch.randn(1, 2, 150, 32, dtype=torch.bfloat16))
          for _ in range(2)]
    cache = _Cache([_Layer(k, v) for k, v in kv])
    sd.CTL.reset()
    try:
        assert sd.share_prefix(cache, "bf16") == 150
        for (k, v), (pk, pv) in zip(kv, sd.CTL.prefix_kv):
            assert pk is k and pv is v                           # untouched: same tensors
        for prec in ("fp8_tensor", "int4_kc"):
            cache = _Cache([_Layer(k, v) for k, v in kv])
            sd.share_prefix(cache, prec)
            for (k, v), (pk, pv), layer in zip(kv, sd.CTL.prefix_kv, cache.layers):
                ek, ev = fake_quant_kv(k, v, prec)
                assert torch.equal(pk, ek) and torch.equal(pv, ev)
                assert layer.keys is pk and layer.values is pv   # replaced in place, not duplicated
    finally:
        sd.CTL.reset()


def test_share_prefix_new_arm_on_tiny_model():
    """A real HF cache path through share_prefix with the new arms (Llama head_dim 32)."""
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()
    ids = torch.randint(0, 97, (1, 140), generator=torch.Generator().manual_seed(1))
    for prec in ("fp8_tensor", "int4_kc"):
        sd.CTL.reset()
        cache = transformers.DynamicCache()
        with torch.no_grad():
            m(input_ids=ids, past_key_values=cache, use_cache=True)
        assert sd.share_prefix(cache, prec) == 140
    sd.CTL.reset()


def test_eval_cli_accepts_all_precisions():
    src = (ROOT / "scripts" / "eval_sparse_decode.py").read_text()
    assert '"--kv-precision", choices=list(PRECISIONS)' in src
