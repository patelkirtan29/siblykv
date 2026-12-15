import torch
import transformers

from sibylkv_exp import sparse_decode as sd
from sibylkv_exp.teacher import extract_rows


def _models():
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    ref = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="eager").eval()
    sp = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()
    sp.load_state_dict(ref.state_dict())
    return ref, sp


def test_targets_match_eager_head_summed_attention():
    ref, sp = _models()
    ids = torch.randint(0, 97, (1, 60), generator=torch.Generator().manual_seed(1))
    rows = torch.tensor([5, 31, 59])
    with torch.no_grad():
        att = ref(input_ids=ids, output_attentions=True).attentions          # per layer [1, Hq, T, T]
    out = extract_rows(sp, ids, rows)
    assert [o["layer"] for o in out] == [0, 1]
    for o, a in zip(out, att):
        want = a[0][:, rows].sum(0) / a.shape[1]                             # head-summed, renormalised
        assert o["target"].shape == (3, 60)
        assert torch.allclose(o["target"], want, atol=1e-5)
        assert torch.allclose(o["target"].sum(-1), torch.ones(3), atol=1e-5)
        assert (o["target"][0, 6:] == 0).all()                               # causal: row 5 sees 0..5 only
        assert o["hidden"].shape == (60, 32) and torch.equal(o["rows"], rows)


def test_hidden_is_the_attention_input():
    """hidden = the normalised layer input that q/k projections consume (the indexer's input)."""
    _, sp = _models()
    ids = torch.randint(0, 97, (1, 20), generator=torch.Generator().manual_seed(2))
    out = extract_rows(sp, ids, torch.tensor([3]))
    layer0 = sp.model.layers[0]
    with torch.no_grad():
        want = layer0.input_layernorm(sp.model.embed_tokens(ids))[0]
    assert torch.allclose(out[0]["hidden"], want, atol=1e-6)


def test_hidden_can_be_offloaded_to_cpu():
    """Long windows: each layer's hidden states go to CPU memory as they are captured (13 GB at 64K)."""
    _, sp = _models()
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(4))
    rows = torch.tensor([10, 39])
    keep = extract_rows(sp, ids, rows)
    off = extract_rows(sp, ids, rows, hidden_device="cpu")
    for a, b in zip(keep, off):
        assert b["hidden"].device.type == "cpu"
        assert torch.equal(a["hidden"].cpu(), b["hidden"]) and torch.equal(a["target"], b["target"])


def test_chunked_extraction_equals_one_pass():
    """Long windows are extracted chunk by chunk through a KV cache (bounded memory): same hidden states and same
    targets as one full causal pass, including rows in different chunks and a final partial chunk."""
    _, sp = _models()
    ids = torch.randint(0, 97, (1, 70), generator=torch.Generator().manual_seed(5))
    rows = torch.tensor([3, 15, 16, 40, 69])
    full = extract_rows(sp, ids, rows)
    for chunk in (16, 32):
        got = extract_rows(sp, ids, rows, hidden_device="cpu", chunk=chunk)
        for a, b in zip(full, got):
            assert torch.equal(a["rows"], b["rows"])
            assert torch.allclose(a["hidden"], b["hidden"], atol=1e-5)
            assert b["target"].shape == (5, 70)
            assert torch.allclose(a["target"], b["target"], atol=1e-5)


def test_chunked_extraction_writes_into_one_buffer_per_layer(monkeypatch):
    """No chunk list + torch.cat copy (2x the window's hidden states in host memory, ~50 GB at 128K): each chunk
    is written straight into one preallocated [T, hidden] tensor per layer."""
    _, sp = _models()
    ids = torch.randint(0, 97, (1, 48), generator=torch.Generator().manual_seed(6))
    calls = []
    real_cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda ts, *a, **k: (calls.append(ts[0].shape) or real_cat(ts, *a, **k)))
    out = extract_rows(sp, ids, torch.tensor([20, 47]), hidden_device="cpu", chunk=16)
    assert not any(len(s) == 2 and s[-1] == 32 for s in calls)                   # never concatenates hidden chunks
    assert out[0]["hidden"].shape == (48, 32)
