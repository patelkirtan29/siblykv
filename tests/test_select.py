"""Page-level selection (sibylkv.select) == the token path (topk -> token mask -> pages_from_tokens)."""
import pytest
import torch

from sibylkv.indexer import indexer_scores
from sibylkv.paged import pages_from_tokens
from sibylkv.select import page_max, pages_for_topk_tokens, pages_from_token_topk, topk_pages

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")


def _token_path(scores, page, topk):
    """Exactly what scripts/bench_kernels.py's select_batched does."""
    tok = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores.topk(topk, 1).indices, True)
    return pages_from_tokens(tok, page)


def _scores(n, P, seed, kind):
    g = torch.Generator().manual_seed(seed)
    if kind == "randn":
        return torch.randn(n, P, generator=g)
    # indexer-shaped scores: sum_h w * relu(q . k). With 16 heads an exact 0 (every head clipped, a tie) has
    # probability 2^-16 per token; with few heads such ties are common, see test_ties_at_threshold.
    qi, w, ki = torch.randn(n, 16, 16, generator=g), torch.randn(n, 16, generator=g), torch.randn(P, 16, generator=g)
    return indexer_scores(qi, w, ki)


@pytest.mark.parametrize("n", [1, 4, 16])
@pytest.mark.parametrize("P,page", [(1000, 16), (1000, 64), (4096, 64), (4133, 64), (130, 16), (65, 64)])
@pytest.mark.parametrize("frac", [0.01, 0.05, 0.3])
@pytest.mark.parametrize("kind", ["randn", "indexer"])
def test_page_topk_equals_token_path(n, P, page, frac, kind):
    scores = _scores(n, P, seed=n * 1000 + P + page, kind=kind)
    topk = max(1, int(frac * P))
    ref = _token_path(scores, page, topk)
    m = ref.sum(1)                                            # pages the top-k tokens touch, per sibling
    assert torch.equal(topk_pages(page_max(scores, page), m), ref)
    assert torch.equal(topk_pages(page_max(scores, page), m, max_budget=int(m.max())), ref)
    assert torch.equal(pages_for_topk_tokens(scores, page, topk), ref)
    assert torch.equal(pages_from_token_topk(scores, page, topk), ref)


def test_ties_at_threshold():
    """When the k-th score is tied, the token path keeps an arbitrary subset of the tied tokens; the threshold
    rule keeps every page holding one (a superset), and both still contain all pages above the threshold."""
    scores = torch.zeros(1, 64)
    scores[0, [3, 40]] = 2.0                                  # pages 0 and 2 (page 16) hold the two top scores
    ref = _token_path(scores, 16, 4)                          # 2 tied zeros join, from whichever pages
    thr = pages_for_topk_tokens(scores, 16, 4)
    assert thr.all() and (ref <= thr).all() and ref[0, [0, 2]].all()


def test_page_max_ignores_padding():
    scores = -torch.rand(2, 130) - 1.0                        # all negative: zero padding would win, -inf must not
    pm = page_max(scores, 16)
    assert pm.shape == (2, 9)
    assert torch.equal(pm[:, :8], scores[:, :128].view(2, 8, 16).amax(-1))
    assert torch.equal(pm[:, 8], scores[:, 128:].amax(-1))


def test_topk_pages_int_and_edge_budgets():
    ps = torch.tensor([[0.1, 0.9, 0.5, 0.3], [0.8, 0.2, 0.7, 0.6]])
    assert topk_pages(ps, 2).tolist() == [[False, True, True, False], [True, False, True, False]]
    assert not topk_pages(ps, 0).any()
    assert topk_pages(ps, 10).all()                           # budget past num_pages: every page
    per = topk_pages(ps, torch.tensor([1, 3]))
    assert per.tolist() == [[False, True, False, False], [True, False, True, True]]
    assert not topk_pages(ps, torch.tensor([0, 0])).any()


@cuda
@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("P", [1000, 65578])
@pytest.mark.parametrize("page", [16, 64, 256])
@pytest.mark.parametrize("slope", [0.0, 0.01])
def test_fused_page_scores_match_page_max(n, P, page, slope):
    from sibylkv.kernels.indexer import batched_index_page_scores, batched_index_scores

    g = torch.Generator(device="cuda").manual_seed(n + P + page)
    qi = torch.randn(n, 16, 64, device="cuda", generator=g).bfloat16()
    w = torch.randn(n, 16, device="cuda", generator=g)
    ki = torch.randn(P, 64, device="cuda", generator=g).bfloat16()
    got = batched_index_page_scores(qi, w, ki, page, negative_slope=slope)
    ref = page_max(batched_index_scores(qi, w, ki, negative_slope=slope), page)
    assert got.shape == (n, -(-P // page)) and got.dtype == torch.float32
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max().item() <= 1e-4 * ref.abs().max().item()
    # selections agree with the token path at the token path's own per-sibling budget
    topk = 2048 if P > 4096 else 64
    tok_sel = _token_path(batched_index_scores(qi, w, ki, negative_slope=slope), page, topk)
    pg_sel = topk_pages(got, tok_sel.sum(1))
    assert (pg_sel == tok_sel).float().mean().item() >= 0.999
