import torch

import pytest

from sibylkv.paged import PagedPrefix, pages_from_tokens, union_plan


def test_round_trip_partial_last_page():
    g = torch.Generator().manual_seed(0)
    K, V = torch.randn(2, 130, 8, generator=g), torch.randn(2, 130, 8, generator=g)
    pp = PagedPrefix.from_dense(K, V, page=16)
    assert pp.k.shape == (9, 16, 2, 8) and pp.length == 130 and pp.page == 16
    k2, v2 = pp.to_dense()
    assert torch.equal(k2, K) and torch.equal(v2, V)
    assert (pp.k[8, 2:] == 0).all() and (pp.v[8, 2:] == 0).all()   # 130 = 8*16 + 2


def test_pages_from_tokens():
    tok = torch.zeros(1, 130, dtype=torch.bool)
    tok[0, [0, 17, 129]] = True
    pages = pages_from_tokens(tok, 16)
    assert pages.shape == (1, 9)
    assert pages[0].nonzero().flatten().tolist() == [0, 1, 8]


def _sel():
    sel = torch.zeros(3, 6, dtype=torch.bool)
    sel[0, [0, 2]] = True
    sel[1, [2, 5]] = True
    return sel                                    # sibling 2 empty, pages 1, 3, 4 unused


def test_union_plan_compact():
    union, hits = union_plan(_sel(), "own")
    assert union.dtype == torch.int32 and union.tolist() == [0, 2, 5]
    assert hits.dtype == torch.int8 and hits.tolist() == [[1, 1, 0], [0, 1, 1], [0, 0, 0]]
    union, hits = union_plan(_sel(), "union")
    assert union.tolist() == [0, 2, 5] and hits.tolist() == [[1, 1, 1]] * 3


def test_union_plan_dense_matches_compact():
    """compact=False lists every page; restricted to the compact union it gives the same hits, else zeros."""
    sel = _sel()
    for attend in ("own", "union"):
        cu, ch = union_plan(sel, attend)
        du, dh = union_plan(sel, attend, compact=False)
        assert du.tolist() == list(range(6)) and dh.shape == (3, 6) and dh.is_contiguous()
        assert torch.equal(dh[:, cu.long()], ch)
        unused = torch.tensor([1, 3, 4])
        assert (dh[:, unused] == 0).all()


def test_union_plan_rejects_bad_attend():
    with pytest.raises(ValueError):
        union_plan(_sel(), "all")
