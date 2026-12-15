import math

import pytest
import torch
import transformers

from sibylkv_exp import sparse_decode as sd
from sibylkv_exp.indexer_train import (IndexerStack, distill_loss, distill_step, load_stack, log_probs,
                                       save_stack, topk_mass_recall)
from sibylkv_exp.teacher import extract_rows


def _teacher(sharpen=6.0):
    """Tiny Llama with sharpened q/k so its attention is peaked (a learnable, non-uniform target)."""
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM._from_config(cfg, attn_implementation="sibyl_sparse").eval()
    with torch.no_grad():
        for layer in m.model.layers:
            layer.self_attn.q_proj.weight.mul_(sharpen)
            layer.self_attn.k_proj.weight.mul_(sharpen)
    return m


def _examples(model, seed, t=96, r=16):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 97, (1, t), generator=g)
    rows = torch.randperm(t - 32, generator=g)[:r].sort().values + 32
    return extract_rows(model, ids, rows)


def test_log_probs_are_causal_and_normalised():
    stack = IndexerStack(hidden=32, layers=1, n_heads=2, head_dim=8)
    h = torch.randn(40, 32)
    rows = torch.tensor([0, 7, 39])
    lp = log_probs(stack[0], h, rows)
    assert lp.shape == (3, 40)
    assert torch.isinf(lp[1, 8:]).all() and torch.isfinite(lp[1, :8]).all()    # row 7 sees 0..7 only
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-5)
    assert lp[0, 0] == 0                                                         # row 0 has one choice


def test_rope_makes_scores_depend_on_relative_position():
    """Same hidden states at shifted positions give the same scores (RoPE is relative)."""
    torch.manual_seed(0)
    idx = IndexerStack(hidden=16, layers=1, n_heads=2, head_dim=8)[0]
    h = torch.randn(10, 16)
    s0 = idx.scores(h[9:], torch.tensor([9]), h, torch.arange(10))
    s1 = idx.scores(h[9:], torch.tensor([109]), h, torch.arange(100, 110))
    assert torch.allclose(s0, s1, atol=1e-4)


def test_distillation_learns_the_teacher():
    """Plan Task 6 Step 1: 50 steps cut the loss by >= 30% and held-out top-k mass recall beats the untrained
    indexer."""
    teacher = _teacher()
    train = [_examples(teacher, s) for s in range(4)]
    held = _examples(teacher, 100)
    torch.manual_seed(1)
    stack = IndexerStack(hidden=32, layers=2, n_heads=4, head_dim=16)
    before = topk_mass_recall(stack, held, k=8)
    loss0 = distill_loss(stack, held).item()
    opt = torch.optim.AdamW(stack.parameters(), lr=3e-3)
    for step in range(50):
        distill_step(stack, train[step % len(train)], opt)
    loss1 = distill_loss(stack, held).item()
    after = topk_mass_recall(stack, held, k=8)
    assert loss1 <= 0.7 * loss0, (loss0, loss1)
    for b, a in zip(before, after):
        assert a["indexer_mass"] > b["indexer_mass"], (b, a)
        assert a["indexer_mass"] <= a["oracle_mass"] + 1e-6


def test_topk_mass_recall_of_the_target_itself_is_perfect():
    teacher = _teacher()
    ex = _examples(teacher, 3)
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    res = topk_mass_recall(stack, ex, k=8, scores_fn=lambda layer, e: e["target"].log())   # scores = target
    for r in res:
        assert math.isclose(r["indexer_mass"], r["oracle_mass"], rel_tol=1e-5)
        assert math.isclose(r["recall"], 1.0, rel_tol=1e-5)


def test_huge_hidden_states_do_not_kill_the_relu():
    """Late layers have hidden states with huge norms; scores must stay non-constant and keep a gradient
    (a dead ReLU gives all-zero scores, a uniform softmax and zero gradient)."""
    torch.manual_seed(4)
    stack = IndexerStack(hidden=32, layers=1, n_heads=4, head_dim=16)
    h = torch.randn(64, 32)
    h[:, 0] += 3000.0                                                            # one massive activation channel
    rows = torch.arange(32, 64)
    target = torch.zeros(32, 64)
    target[:, 0] = 1.0                                                           # all mass on the first token
    loss = distill_loss(stack, [dict(layer=0, hidden=h, rows=rows, target=target)])
    loss.backward()
    lp = log_probs(stack[0], h, rows)
    assert lp[:, :33].std(-1).min() > 0                                          # scores not all equal
    assert stack[0].wq.weight.grad.abs().sum() > 0 and stack[0].wk.weight.grad.abs().sum() > 0


def _force_dead(idx, h):
    """Weights that make every q.k negative for these hidden states (what diag_indexer found in layers 19-27)."""
    with torch.no_grad():
        d = h.mean(0) / h.mean(0).norm()                                        # the shared direction
        idx.wk.weight.copy_(d[None].repeat(idx.head_dim, 1))
        idx.wq.weight.copy_(-d[None].repeat(idx.n_heads * idx.head_dim, 1))


def test_dead_relu_reproduces_and_leaky_scores_keep_a_gradient():
    torch.manual_seed(8)
    h = torch.randn(64, 32) + 5.0                                                # large common component
    rows = torch.arange(32, 64)
    target = torch.zeros(32, 64)
    target[:, 0] = 1.0
    grads = {}
    for slope in (0.0, 0.01):
        stack = IndexerStack(hidden=32, layers=1, n_heads=2, head_dim=8, rope_dim=0, negative_slope=slope,
                             qk_norm=False)
        _force_dead(stack[0], h)
        raw = stack[0].scores(h[rows], rows, h, torch.arange(64))
        distill_loss(stack, [dict(layer=0, hidden=h, rows=rows, target=target)]).backward()
        grads[slope] = stack[0].wq.weight.grad.abs().sum().item()
        if slope == 0.0:
            assert (raw == 0).all()                                              # the dead state
    assert grads[0.0] == 0.0 and grads[0.01] > 0.0


def test_qk_norm_keeps_scores_alive_for_huge_hidden_states():
    torch.manual_seed(9)
    stack = IndexerStack(hidden=32, layers=1, n_heads=4, head_dim=16)           # defaults: qk_norm, leaky
    h = (torch.randn(64, 32) + 5.0) * 50.0
    raw = stack[0].scores(h[40:], torch.arange(40, 64), h, torch.arange(64))
    assert (raw == 0).float().mean() < 0.5 and raw.std() > 0


def test_eval_reports_flat_rows():
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    ex = _examples(_teacher(), 3)
    res = topk_mass_recall(stack, ex, k=8, scores_fn=lambda layer, e: torch.zeros_like(e["target"]))
    assert all(r["flat_rows"] == 1.0 for r in res)


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(2)
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    path = tmp_path / "idx.pt"
    save_stack(stack, path, meta={"model": "tiny"})
    got, meta = load_stack(path)
    assert meta["model"] == "tiny"
    h, rows = torch.randn(20, 32), torch.tensor([19])
    for a, b in zip(stack, got):
        assert torch.equal(log_probs(a, h, rows), log_probs(b, h, rows))


def test_distill_step_touches_only_the_layers_given():
    teacher = _teacher()
    ex = _examples(teacher, 5)[:1]                                               # layer 0 only
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    before = [p.clone() for p in stack[1].parameters()]
    distill_step(stack, ex, torch.optim.SGD(stack.parameters(), lr=0.1))
    assert all(torch.equal(a, b) for a, b in zip(before, stack[1].parameters()))


def test_train_loop_streams_windows_and_logs_evals():
    from sibylkv_exp.indexer_train import train
    teacher = _teacher()
    g = torch.Generator().manual_seed(7)
    windows = [torch.randint(0, 97, (1, 96), generator=g) for _ in range(6)]
    held = [_examples(teacher, 100)]
    torch.manual_seed(1)
    stack = IndexerStack(hidden=32, layers=2, n_heads=4, head_dim=16)
    logs = []
    recs = train(teacher, windows, held, stack, torch.optim.AdamW(stack.parameters(), lr=3e-3), rows=16,
                 min_row=32, steps_per_window=3, k_list=(8,), eval_every=3, log=logs.append)
    assert recs == logs
    evals = [r for r in recs if r["kind"] == "eval"]
    trains = [r for r in recs if r["kind"] == "train"]
    assert [r["window"] for r in evals] == [0, 3, 6] and len(trains) == 6
    assert len(evals[0]["recall@8"]) == 2                                        # one value per layer
    assert evals[-1]["heldout_kl"] < evals[0]["heldout_kl"]


def test_train_respects_time_budget():
    from sibylkv_exp.indexer_train import train
    teacher = _teacher()
    windows = (torch.randint(0, 97, (1, 64)) for _ in range(1000))
    stack = IndexerStack(hidden=32, layers=2, n_heads=2, head_dim=8)
    recs = train(teacher, windows, [], stack, torch.optim.SGD(stack.parameters(), lr=0.0), rows=4, min_row=16,
                 k_list=(), eval_every=0, max_seconds=1e-9, log=lambda r: None)
    assert any(r["kind"] == "stop" for r in recs)
    assert sum(r["kind"] == "train" for r in recs) == 1


@pytest.mark.parametrize("rope_dim", [0, 8])
def test_rope_dim_zero_is_plain_lightning_indexer(rope_dim):
    from sibylkv.indexer import indexer_scores
    torch.manual_seed(3)
    idx = IndexerStack(hidden=16, layers=1, n_heads=2, head_dim=8, rope_dim=rope_dim, negative_slope=0.0,
                       qk_norm=False)[0]
    h = torch.randn(12, 16)
    got = idx.scores(h[11:], torch.tensor([11]), h, torch.arange(12))
    if rope_dim == 0:
        qi, w = idx.queries(h[11:])
        want = indexer_scores(qi, w, idx.keys(h)) * idx.log_scale.exp()
        assert torch.allclose(got, want, atol=1e-5)
    assert got.shape == (1, 12)


def test_mixed_length_windows():
    from sibylkv_exp.indexer_train import mixed_windows, parse_mix
    mix = parse_mix("8:1,32:3")
    assert mix == [(8, 1.0), (32, 3.0)]
    docs = [list(range(100)), list(range(20))]                                   # doc 1 too short for 32
    g = torch.Generator().manual_seed(0)
    out = [w for _, w in zip(range(400), mixed_windows(docs, mix, g))]
    lens = [w.shape[-1] for w in out]
    assert set(lens) == {8, 32}
    assert 0.65 < lens.count(32) / len(lens) < 0.85                              # ~3/4 by weight
    for w in out:
        assert w.shape[0] == 1
        vals = w[0].tolist()
        assert vals == list(range(vals[0], vals[0] + len(vals)))                # contiguous slice of one doc
        if len(vals) == 32:
            assert vals[-1] < 100                                                # only the long doc fits 32
    again = [w for _, w in zip(range(400), mixed_windows(docs, mix, torch.Generator().manual_seed(0)))]
    assert all(torch.equal(a, b) for a, b in zip(out, again))
    import pytest
    with pytest.raises(ValueError):
        next(mixed_windows([list(range(10))], parse_mix("32:1"), g))           # no doc long enough
