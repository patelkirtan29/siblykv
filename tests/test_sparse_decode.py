import pytest
import torch
import transformers

from sibylkv_exp import sparse_decode as sd

P, N = 200, 3


def _models():
    sd.register()
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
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


def _reference(model):
    """Plain eager attention with the prefix KV copied once per sibling."""
    ids, suf, mask, pos, step, nxt_pos = _inputs()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache.batch_repeat_interleave(N)
        full = torch.cat([torch.ones(N, P, dtype=torch.long), mask], 1)
        a = model(input_ids=suf, attention_mask=full, position_ids=pos, past_key_values=cache, use_cache=True).logits
        full = torch.cat([full, torch.ones(N, 1, dtype=torch.long)], 1)
        b = model(input_ids=step, attention_mask=full, position_ids=nxt_pos[:, None], past_key_values=cache,
                  use_cache=True).logits
    return a[:, -1], b[:, -1]


def _shared(model, mode="dense", topk=P, block=16):
    """sibyl_sparse: prefix prefilled once, stored once; siblings' cache holds only their own tokens."""
    ids, suf, mask, pos, step, nxt_pos = _inputs()
    sd.CTL.reset()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
        sd.share_prefix(cache)
        sd.CTL.configure(mode, topk, block)
        sd.CTL.active = True
        own = transformers.DynamicCache()
        a = model(input_ids=suf, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True).logits
        m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long)], 1)
        b = model(input_ids=step, attention_mask=m, position_ids=nxt_pos[:, None], past_key_values=own,
                  use_cache=True).logits
    sd.CTL.reset()
    return a[:, -1], b[:, -1]


def test_shared_prefix_matches_copied_prefix_reference():
    ref, sp = _models()
    ra, rb = _reference(ref)
    for mode in ("dense", "topk_tok", "topk_blk", "union_blk"):   # k = P keeps every prefix token
        a, b = _shared(sp, mode, topk=P)
        assert torch.allclose(a, ra, atol=1e-5) and torch.allclose(b, rb, atol=1e-5), mode


@pytest.mark.parametrize("mode", ["topk_tok", "topk_blk", "union_blk"])
def test_sparse_modes_change_output(mode):
    ref, sp = _models()
    _, rb = _reference(ref)
    _, b = _shared(sp, mode, topk=10)
    assert not torch.allclose(b, rb, atol=1e-3)


def test_more_context_is_closer_to_dense():
    ref, sp = _models()
    _, rb = _reference(ref)
    err = {m: (_shared(sp, m, topk=10)[1] - rb).abs().max().item() for m in ("topk_tok", "topk_blk", "union_blk")}
    assert err["union_blk"] <= err["topk_blk"] <= err["topk_tok"]


def test_prefix_keep_nesting():
    s = torch.rand(4, 2, 130)
    tok = sd.prefix_keep(s, "topk_tok", 9, 16)
    blk = sd.prefix_keep(s, "topk_blk", 9, 16)
    uni = sd.prefix_keep(s, "union_blk", 9, 16)
    assert (tok.sum(-1) == 9).all()
    assert (tok <= blk).all() and (blk <= uni).all()          # token picks inside own blocks inside the union
    assert (uni == uni[:1]).all()                              # every sibling sees the same union
    assert blk.shape[-1] == 130                                # last partial block trimmed


def test_union_blk_ignores_other_siblings_padding():
    """Changing only sibling 1's pad token ids must not move sibling 0 (review issue 1)."""
    _, sp = _models()
    ids, suf, mask, pos, step, nxt_pos = _inputs()

    def last_logits(suffix):
        sd.CTL.reset()
        cache = transformers.DynamicCache()
        with torch.no_grad():
            sp(input_ids=ids, past_key_values=cache, use_cache=True)
            sd.share_prefix(cache)
            sd.CTL.configure("union_blk", 10, 16)
            sd.CTL.active = True
            own = transformers.DynamicCache()
            sp(input_ids=suffix, attention_mask=mask, position_ids=pos, past_key_values=own, use_cache=True)
            m = torch.cat([mask, torch.ones(N, 1, dtype=torch.long)], 1)
            out = sp(input_ids=step, attention_mask=m, position_ids=nxt_pos[:, None], past_key_values=own,
                     use_cache=True).logits[:, -1]
        sd.CTL.reset()
        return out

    other = suf.clone()
    other[1, :2] = (other[1, :2] + 7) % 97          # sibling 1's two pad positions (length 3 of 5)
    assert torch.allclose(last_logits(suf)[0], last_logits(other)[0], atol=1e-6)


def test_finished_siblings_leave_the_union():
    """A sibling marked finished (row_valid False) must not add blocks to the shared union."""
    s = torch.zeros(3, 1, 64)
    s[0, 0, :4] = 1.0           # sibling 0 picks block 0
    s[1, 0, 60:] = 1.0          # sibling 1 picks block 3
    s[2, 0, 30:34] = 1.0        # sibling 2 (finished) picks block 1/2
    keep = sd.prefix_keep(s, "union_blk", 4, 16, valid=torch.tensor([True, True, False]))
    blocks = keep[0, 0].view(4, 16).any(-1).tolist()
    assert blocks == [True, False, False, True]


def test_save_pages_shapes():
    """Task 4: with CTL.save_pages, every restricted decode call records each sibling's own top-k pages."""
    _, sp = _models()
    ids, _, _, _, step, nxt_pos = _inputs()
    sd.CTL.reset()
    cache = transformers.DynamicCache()
    with torch.no_grad():
        sp(input_ids=ids, past_key_values=cache, use_cache=True)
        sd.share_prefix(cache)
        sd.CTL.configure("topk_blk", 10, 16)
        sd.CTL.save_pages, sd.CTL.active = True, True
        own = transformers.DynamicCache()
        sp(input_ids=step, position_ids=nxt_pos[:, None], past_key_values=own, use_cache=True)
    pages = sd.collect_pages(n_layers=2)
    sd.CTL.reset()
    assert pages.shape == (1, 2, N, 13) and pages.dtype == torch.bool
    assert pages.any(-1).all()


def test_shared_blk_with_zero_bonus_is_topk_blk():
    s = torch.rand(4, 1, 200, generator=torch.Generator().manual_seed(11))
    a = sd.prefix_keep(s, "topk_blk", 12, 16)
    b = sd.prefix_keep(s, "shared_blk", 12, 16, bonus=0.0)
    assert torch.equal(a, b)


def test_shared_blk_keeps_each_siblings_page_budget():
    s = torch.rand(4, 1, 200, generator=torch.Generator().manual_seed(12))
    own = sd.prefix_keep(s, "topk_blk", 12, 16)[:, 0].view(4, -1)
    for bonus in (0.1, 0.3, 5.0):
        got = sd.prefix_keep(s, "shared_blk", 12, 16, bonus=bonus)[:, 0]
        pages = torch.nn.functional.pad(got, (0, 8)).view(4, 13, 16).any(-1)
        own_pages = torch.nn.functional.pad(own, (0, 8)).view(4, 13, 16).any(-1)
        assert torch.equal(pages.sum(-1), own_pages.sum(-1)), bonus


def test_shared_blk_large_bonus_moves_siblings_onto_majority_pages():
    """Siblings 0-2 pick pages 0-2; sibling 3 picks pages 9-11. With a large bonus, sibling 3 switches to the
    pages the others picked, and the group's union shrinks from 6 pages to 3."""
    s = torch.zeros(4, 1, 192)
    for i in range(3):
        s[i, 0, [1, 17, 33]] = 1.0                                   # pages 0, 1, 2 (block 16)
    s[3, 0, [145, 161, 177]] = 1.0                                   # pages 9, 10, 11
    s += 1e-3 * torch.rand(4, 1, 192, generator=torch.Generator().manual_seed(13))
    def union(keep):
        return int(keep[:, 0].view(4, 12, 16).any(-1).any(0).sum())
    assert union(sd.prefix_keep(s, "topk_blk", 3, 16)) == 6
    got = sd.prefix_keep(s, "shared_blk", 3, 16, bonus=10.0)
    assert union(got) == 3
    assert got[3, 0].view(12, 16).any(-1).nonzero().flatten().tolist() == [0, 1, 2]


def test_shared_blk_ignores_finished_siblings():
    s = torch.zeros(3, 1, 64)
    s[0, 0, 1] = s[1, 0, 2] = 1.0                                    # siblings 0 and 1 pick page 0
    s[2, 0, 50] = 1.0                                                # finished sibling picks page 3
    s += 1e-3 * torch.rand(3, 1, 64, generator=torch.Generator().manual_seed(14))
    keep = sd.prefix_keep(s, "shared_blk", 1, 16, bonus=10.0, valid=torch.tensor([True, True, False]))
    assert not keep[0, 0, 48:].any() and not keep[1, 0, 48:].any()


def test_save_pages_records_the_pages_shared_blk_keeps():
    """Recording for the shared_blk race: CTL.pages must hold the pages each sibling actually attends to (its
    shared_blk picks), not its own top-k pages."""
    _, sp = _models()
    ids, _, _, _, step, nxt_pos = _inputs()
    saved = {}
    for mode, bonus in (("topk_blk", 0.0), ("shared_blk", 10.0)):
        sd.CTL.reset()
        cache = transformers.DynamicCache()
        with torch.no_grad():
            sp(input_ids=ids, past_key_values=cache, use_cache=True)
            sd.share_prefix(cache)
            sd.CTL.configure(mode, 10, 16, bonus)
            sd.CTL.save_pages, sd.CTL.active = True, True
            own = transformers.DynamicCache()
            sp(input_ids=step, position_ids=nxt_pos[:, None], past_key_values=own, use_cache=True)
        saved[mode] = sd.collect_pages(n_layers=2)
        sd.CTL.reset()
    a, b = saved["topk_blk"], saved["shared_blk"]
    assert a.shape == b.shape
    assert torch.equal(a.sum(-1), b.sum(-1))                                     # same page budget per sibling
    # layer 0 sees identical scores in both runs, so its own top-k pages are identical: only recording the kept
    # (shared) pages makes the group union smaller there
    assert b[0, 0].any(0).sum() < a[0, 0].any(0).sum()
