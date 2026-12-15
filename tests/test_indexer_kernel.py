import pytest
import torch

from sibylkv.indexer import indexer_scores, select_topk

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs CUDA")


def _case(n, P, hi=8, di=64, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qi = torch.randn(n, hi, di, device="cuda", generator=g).bfloat16()
    w = torch.randn(n, hi, device="cuda", generator=g)
    ki = torch.randn(P, di, device="cuda", generator=g).bfloat16()
    return qi, w, ki


@cuda
@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("P", [1000, 65536])
def test_matches_reference(n, P):
    from sibylkv.kernels.indexer import batched_index_scores

    qi, w, ki = _case(n, P)
    got = batched_index_scores(qi, w, ki)
    ref = indexer_scores(qi.float(), w, ki.float())
    assert got.shape == (n, P) and got.dtype == torch.float32
    assert (got - ref).abs().max().item() <= 2e-3 * ref.abs().max().item()


@cuda
@pytest.mark.parametrize("n", [8, 32])
def test_topk_agrees(n):
    from sibylkv.kernels.indexer import batched_index_scores

    qi, w, ki = _case(n, 65536, seed=1)
    k = 2048
    a = select_topk(batched_index_scores(qi, w, ki), k)
    b = select_topk(indexer_scores(qi.float(), w, ki.float()), k)
    agree = torch.stack([torch.isin(a[i], b[i]).float().mean() for i in range(n)]).mean().item()
    assert agree >= 0.999


@cuda
@pytest.mark.parametrize("n", [1, 32])
def test_leaky_matches_trained_indexer_math(n):
    """negative_slope > 0: same scores as RopeIndexer's leaky ReLU (the trained indexer)."""
    from sibylkv.kernels.indexer import batched_index_scores

    qi, w, ki = _case(n, 4096, seed=2)
    got = batched_index_scores(qi, w, ki, negative_slope=0.01)
    s = torch.einsum("nhd,ld->nhl", qi.float(), ki.float())
    ref = torch.einsum("nh,nhl->nl", w, torch.nn.functional.leaky_relu(s, 0.01))
    assert (got - ref).abs().max().item() <= 2e-3 * ref.abs().max().item()
    relu = batched_index_scores(qi, w, ki)
    assert not torch.allclose(got, relu)
