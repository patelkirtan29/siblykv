import pytest
import torch

from sibylkv.attention import masked_attention, merge_partial, suffix_attention
from sibylkv.paged import PagedPrefix, union_plan
from sibylkv.sparse import union_gather_sparse

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")
TOL = 2e-3


def _case(n, hq, hkv, P, page, d=64, density=0.2, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    K = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    V = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    q = torch.randn(n, hq, d, device="cuda", generator=g).bfloat16()
    pages = -(-P // page)
    sel = torch.rand(n, pages, device="cuda", generator=g) < density
    sel[:, 0] |= ~sel.any(1)                       # every sibling picks at least one page
    return q, K, V, PagedPrefix.from_dense(K, V, page), sel


def _tok(sel, page, P):
    return sel.repeat_interleave(page, 1)[:, :P]


def _check(out, lse, ref_out, ref_lse):
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), live)
    assert (out - ref_out).abs().max().item() < TOL
    assert (lse[live] - ref_lse[live]).abs().max().item() < TOL


@cuda
@pytest.mark.parametrize("n", [1, 4, 16, 32])
@pytest.mark.parametrize("hq,hkv", [(4, 4), (8, 2), (28, 4)])
@pytest.mark.parametrize("page", [16, 64])
def test_matches_reference_own(n, hq, hkv, page):
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(n, hq, hkv, 1000, page)
    out, lse = union_decode(q, pp, sel, attend="own")
    ref_out, ref_lse, _ = union_gather_sparse(q.float(), K.float(), V.float(), _tok(sel, page, 1000), page)
    _check(out, lse, ref_out, ref_lse)


@cuda
@pytest.mark.parametrize("n", [1, 16, 32])
@pytest.mark.parametrize("hq,hkv", [(8, 2), (28, 4)])
@pytest.mark.parametrize("page", [16, 64])
def test_matches_reference_union(n, hq, hkv, page):
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(n, hq, hkv, 1000, page)
    out, lse = union_decode(q, pp, sel, attend="union")
    union = _tok(sel.any(0, keepdim=True).expand_as(sel), page, 1000)
    ref_out, ref_lse = masked_attention(q.float(), K.float(), V.float(), union)
    _check(out, lse, ref_out, ref_lse)


@cuda
def test_disjoint_and_mixed_chunks():
    """Siblings pick disjoint pages, interleaved so every chunk mixes pages of different siblings."""
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, _ = _case(4, 8, 2, 1000, 16)
    sel = torch.zeros(4, pp.num_pages, dtype=torch.bool, device="cuda")
    for p in range(pp.num_pages):
        sel[p % 4, p] = p % 3 != 0
    out, lse = union_decode(q, pp, sel, attend="own")
    ref_out, ref_lse = masked_attention(q.float(), K.float(), V.float(), _tok(sel, 16, 1000))
    _check(out, lse, ref_out, ref_lse)


@cuda
@pytest.mark.parametrize("page", [16, 64])
def test_all_pages_equals_dense(page):
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, _ = _case(8, 28, 4, 1000, page)
    sel = torch.ones(8, pp.num_pages, dtype=torch.bool, device="cuda")
    out, lse = union_decode(q, pp, sel)
    ref_out, ref_lse = masked_attention(q.float(), K.float(), V.float())
    _check(out, lse, ref_out, ref_lse)


@cuda
def test_long_prefix_is_stable():
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(16, 28, 4, 65536, 16, d=128, density=0.03)
    out, lse = union_decode(q, pp, sel, attend="own")
    ref_out, ref_lse = masked_attention(q.float(), K.float(), V.float(), _tok(sel, 16, 65536))
    _check(out, lse, ref_out, ref_lse)


@cuda
def test_empty_row_is_noop():
    """A sibling with no selected page returns an empty partial; merging it with its suffix gives the suffix."""
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(3, 8, 2, 1000, 16)
    sel[1] = False
    out, lse = union_decode(q, pp, sel, attend="own")
    assert torch.isneginf(lse[1]).all() and (out[1] == 0).all()
    ks = torch.randn(3, 2, 5, 64, device="cuda")
    vs = torch.randn(3, 2, 5, 64, device="cuda")
    s_out, s_lse = suffix_attention(q.float(), ks, vs)
    m_out, m_lse = merge_partial(out, lse, s_out, s_lse)
    assert torch.allclose(m_out[1], s_out[1], atol=1e-6) and torch.allclose(m_lse[1], s_lse[1], atol=1e-6)


@cuda
def test_all_empty_union():
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(2, 8, 2, 1000, 16)
    out, lse = union_decode(q, pp, torch.zeros_like(sel))
    assert torch.isneginf(lse).all() and (out == 0).all()


@cuda
@pytest.mark.parametrize("attend", ["own", "union"])
@pytest.mark.parametrize("compact", [True, False])
def test_precomputed_plan_matches_default(attend, compact):
    """plan=union_plan(...) (built outside the call, e.g. for CUDA graphs) gives the same result as plan=None."""
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(8, 28, 4, 1000, 16)
    sel[3] = False
    ref_out, ref_lse = union_decode(q, pp, sel, attend=attend)
    out, lse = union_decode(q, pp, sel, attend=attend, plan=union_plan(sel, attend, compact=compact))
    _check(out, lse, ref_out, ref_lse)


@cuda
def test_dense_plan_is_cuda_graph_safe():
    """A compact=False plan built inside the graph: replay after changing sel in place follows the new sel."""
    from sibylkv.kernels.union_decode import union_decode

    q, K, V, pp, sel = _case(4, 8, 2, 1000, 16)
    static_sel = sel.clone()

    def step():
        return union_decode(q, pp, static_sel, plan=union_plan(static_sel, "own", compact=False))

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = step()
    new_sel = torch.rand(sel.shape, device="cuda") < 0.3
    new_sel[:, 0] = True
    static_sel.copy_(new_sel)
    graph.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = union_decode(q, pp, new_sel, attend="own")
    _check(out, lse, ref_out, ref_lse)
