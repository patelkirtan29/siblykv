"""Task 7: decoding with a trained indexer in place of the oracle (sibylkv_exp.indexer_select)."""
import torch
import transformers

from sibylkv_exp import sparse_decode as sd
from sibylkv_exp.indexer_select import IndexerSelector
from sibylkv_exp.indexer_train import IndexerStack
from sibylkv_exp.teacher import extract_rows

P, N = 200, 3


def _model():
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()


def _inputs():
    ids = torch.randint(0, 97, (1, P), generator=torch.Generator().manual_seed(1))
    lens = [5, 3, 4]
    suf = torch.randint(1, 97, (N, 5), generator=torch.Generator().manual_seed(2))
    mask = torch.tensor([[0] * (5 - n) + [1] * n for n in lens])
    pos = torch.tensor([[P] * (5 - n) + list(range(P, P + n)) for n in lens])
    step = torch.randint(1, 97, (N, 1), generator=torch.Generator().manual_seed(3))
    return ids, suf, mask, pos, step, torch.tensor(lens) + P


def _run(model, mode="topk_tok", topk=10, block=16, selector=None, chunk=P):
    """Prefill the prefix once (in chunks), share it, then suffix + one decode step; returns decode logits."""
    ids, suf, mask, pos, step, nxt_pos = _inputs()
    sd.CTL.reset()
    sd.CTL.selector = selector
    if selector is not None:
        selector.reset()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        for s in range(0, P, chunk):
            model(input_ids=ids[:, s: s + chunk], past_key_values=cache, use_cache=True)
        sd.share_prefix(cache)
        sd.CTL.configure(mode, topk, block)
        sd.CTL.active = True
        own = transformers.DynamicCache()
        model(input_ids=suf, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True)
        m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long)], 1)
        out = model(input_ids=step, attention_mask=m, position_ids=nxt_pos[:, None], past_key_values=own,
                    use_cache=True).logits[:, -1]
    log = list(sd.CTL.log)
    sd.CTL.reset()
    sd.CTL.selector = None
    return out, log


class OracleStub:
    """Plan Task 7 Step 1: a selector that returns the oracle's own scores."""

    def reset(self):
        pass

    def select(self, layer, oracle):
        return oracle


def test_oracle_stub_selector_equals_oracle_path_exactly():
    model = _model()
    for mode in ("topk_tok", "topk_blk", "union_blk"):
        want, _ = _run(model, mode)
        got, _ = _run(model, mode, selector=OracleStub())
        assert torch.equal(got, want), mode


def test_indexer_selector_keys_equal_keys_from_full_hidden_states():
    """Keys are built chunk by chunk during the prefix prefill and must equal the indexer's keys over the whole
    prefix at positions 0..P-1."""
    model = _model()
    torch.manual_seed(5)
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    sel = IndexerSelector(stack).attach(model)
    _run(model, selector=sel, chunk=64)
    sel.detach()                                                                 # extract_rows runs a plain pass
    ids = _inputs()[0]
    full = extract_rows(model, ids, torch.tensor([P - 1]))
    for e in full:
        want = stack[e["layer"]].rotated_keys(e["hidden"], torch.arange(P))
        assert sel.keys[e["layer"]].shape == (P, 8)
        assert torch.allclose(sel.keys[e["layer"]], want, atol=1e-5)
    sel.detach()


def test_indexer_selector_scores_decode_queries_at_their_positions():
    model = _model()
    torch.manual_seed(6)
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    sel = IndexerSelector(stack).attach(model)
    _run(model, selector=sel)
    nxt_pos = _inputs()[5]
    assert torch.equal(sel.last_positions[0].flatten(), nxt_pos)                # decode step positions
    s = sel.last_scores[1]
    assert s.shape == (N, 1, P)
    hq = sel.last_hidden[1][:, -1]
    want = stack[1].scores_from_keys(hq, nxt_pos, sel.keys[1])
    assert torch.allclose(s[:, 0], want, atol=1e-5)
    sel.detach()


def test_indexer_selection_with_k_equal_prefix_is_dense():
    model = _model()
    sel = IndexerSelector(IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)).attach(model)
    dense, _ = _run(model, "dense")
    for mode in ("topk_tok", "topk_blk", "union_blk"):
        got, _ = _run(model, mode, topk=P, selector=sel)
        assert torch.allclose(got, dense, atol=1e-5), mode
    sel.detach()


def test_indexer_selection_differs_from_oracle_and_keeps_k():
    model = _model()
    torch.manual_seed(7)
    sel = IndexerSelector(IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)).attach(model)
    oracle, _ = _run(model, "topk_tok", topk=10)
    got, log = _run(model, "topk_tok", topk=10, selector=sel)
    assert not torch.allclose(got, oracle, atol=1e-4)
    assert all(r["attended"] == 10 for r in log)
    sel.detach()


def _eval_script():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "eval_sparse_decode.py"
    spec = importlib.util.spec_from_file_location("eval_sparse_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_script_attaches_a_checkpoint(tmp_path):
    import pytest
    from sibylkv_exp.indexer_train import save_stack
    ev = _eval_script()
    model = _model()
    save_stack(IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8), tmp_path / "ok.pt", meta={"model": "tiny"})
    sel = ev.attach_indexer(model, str(tmp_path / "ok.pt"))
    assert sd.CTL.selector is sel and len(sel.handles) == 4
    sel.detach()
    sd.CTL.selector = None
    save_stack(IndexerStack(hidden=32, layers=3, n_heads=2, head_dim=8), tmp_path / "bad.pt")
    with pytest.raises(SystemExit):
        ev.attach_indexer(model, str(tmp_path / "bad.pt"))
    with pytest.raises(SystemExit):
        ev.attach_indexer(model, None)


def test_detach_removes_hooks():
    model = _model()
    sel = IndexerSelector(IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)).attach(model)
    sel.detach()
    sel.reset()
    _run(model, "dense")
    assert sel.keys == {}


def test_eval_settings_add_shared_blk_per_bonus_and_configure_parses_it():
    import argparse
    ev = _eval_script()
    a = argparse.Namespace(modes=["topk_blk", "shared_blk"], topk_ratios=[0.5], block_sizes=[16],
                           share_bonuses=[0.1, 0.3])
    got = ev.settings(a)
    assert got == [("topk_blk", 0.5, 16), ("shared_blk~0.1", 0.5, 16), ("shared_blk~0.3", 0.5, 16)]
    ev.configure("shared_blk~0.3", 0.5, 16, 100)
    assert sd.CTL.mode == "shared_blk" and sd.CTL.bonus == 0.3 and sd.CTL.topk == 50
    ev.configure("topk_blk", 0.5, 16, 100)
    assert sd.CTL.mode == "topk_blk" and sd.CTL.bonus == 0.0
    sd.CTL.reset()
