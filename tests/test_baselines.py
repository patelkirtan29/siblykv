import pytest
import torch

from sibylkv.baselines import pages_csr


def test_pages_csr_lists_each_siblings_pages_and_last_page_length():
    # P = 70 tokens, page 16 -> pages 0..4, last page holds 70 - 64 = 6 tokens
    sel = torch.tensor([[1, 0, 1, 0, 1],      # ends on the partial last page
                        [0, 1, 0, 0, 0],      # ends on a full page
                        [1, 1, 1, 1, 1]], dtype=torch.bool)
    indptr, indices, last = pages_csr(sel, length=70, page=16)
    assert indptr.tolist() == [0, 3, 4, 9]
    assert indices.tolist() == [0, 2, 4, 1, 0, 1, 2, 3, 4]
    assert last.tolist() == [6, 16, 6]
    assert indptr.dtype == indices.dtype == last.dtype == torch.int32


def test_pages_csr_dense_is_every_page_per_sibling():
    sel = torch.ones(2, 3, dtype=torch.bool)
    indptr, indices, last = pages_csr(sel, length=48, page=16)
    assert indptr.tolist() == [0, 3, 6] and indices.tolist() == [0, 1, 2, 0, 1, 2] and last.tolist() == [16, 16]


def test_union_csr_lists_the_groups_pages_once():
    from sibylkv.baselines import union_csr
    sel = torch.tensor([[1, 0, 0, 1], [0, 0, 1, 1]], dtype=torch.bool)       # 4 pages of 16, P = 50 -> tail 2
    idx, last = union_csr(sel, 50, 16)
    assert idx.tolist() == [0, 2, 3] and idx.dtype == torch.int32 and last == 2
    idx, last = union_csr(sel[:, :3], 48, 16)                                  # union misses no tail here
    assert idx.tolist() == [0, 2] and last == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer needs CUDA")
def test_flashinfer_union_matches_union_decode():
    pytest.importorskip("flashinfer")
    from sibylkv.baselines import FlashInferBaselines
    from sibylkv.kernels.union_decode import union_decode
    from sibylkv.paged import PagedPrefix
    g = torch.Generator(device="cuda").manual_seed(0)
    P, page, n, hq, hkv, d = 4133, 64, 8, 28, 4, 128
    K = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    V = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    pp = PagedPrefix.from_dense(K, V, page)
    sel = torch.rand(n, pp.num_pages, device="cuda", generator=g) < 0.2
    sel[0, -1] = True                                                          # the partial last page is in
    q = torch.randn(n, hq, d, device="cuda", generator=g).bfloat16()
    fi = FlashInferBaselines(pp, n, hq, d ** -0.5)
    fi.plan_shared_union(sel)
    got, _ = fi.run(fi.shared_union, q)
    want, _ = union_decode(q, pp, sel, scale=d ** -0.5, attend="union")
    assert (got - want.float()).abs().max().item() < 2e-2
