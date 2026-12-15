import pytest
import torch

from sibylkv.paged import PagedPrefix

FP8 = getattr(torch, "float8_e4m3fn", None)
needs_fp8 = pytest.mark.skipif(FP8 is None, reason="torch has no float8_e4m3fn")
needs_fi = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer needs CUDA")


def _prefix(device="cpu", P=70, page=16, hkv=2, d=8, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    K = torch.randn(hkv, P, d, device=device, generator=g).bfloat16()
    V = (3 * torch.randn(hkv, P, d, device=device, generator=g)).bfloat16()
    return PagedPrefix.from_dense(K, V, page)


@needs_fp8
def test_to_fp8_paged_uses_per_tensor_absmax_over_448():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _prefix()
    q, ks, vs = to_fp8_paged(pp)
    assert q.k.dtype == q.v.dtype == FP8
    assert q.k.shape == pp.k.shape and q.v.shape == pp.v.shape
    assert q.page == pp.page and q.length == pp.length
    assert isinstance(ks, float) and isinstance(vs, float)
    assert ks == pytest.approx(pp.k.float().abs().max().item() / 448, rel=1e-6)
    assert vs == pytest.approx(pp.v.float().abs().max().item() / 448, rel=1e-6)
    # the largest value maps to the top of the e4m3 range, and dequantizing recovers the input closely
    assert q.k.float().abs().max().item() == 448.0
    for x, s, ref in ((q.k, ks, pp.k), (q.v, vs, pp.v)):
        deq = x.float() * s
        assert torch.isfinite(deq).all()
        # e4m3 has 3 mantissa bits: relative error <= 2^-4 for normals, plus a small absolute floor
        assert ((deq - ref.float()).abs() <= ref.float().abs() / 16 + s * 2 ** -6).all()


@needs_fp8
def test_to_fp8_paged_zero_tensor_gets_unit_scale_and_stays_zero():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _prefix()
    pp = PagedPrefix(torch.zeros_like(pp.k), pp.v, pp.page, pp.length)
    q, ks, vs = to_fp8_paged(pp)
    assert ks == 1.0 and vs > 0
    assert torch.isfinite(q.k.float()).all() and (q.k.float() == 0).all()
    assert torch.isfinite(q.v.float()).all()


@needs_fp8
def test_kv_bytes_halves_under_fp8():
    from sibylkv.kv_fp8 import kv_bytes, to_fp8_paged
    pp = _prefix()
    assert kv_bytes(pp) == 2 * pp.k.numel() * 2                  # K + V, 2 bytes each
    assert kv_bytes(to_fp8_paged(pp)[0]) == kv_bytes(pp) // 2


@needs_fp8
def test_to_fp8_paged_tensor_granularity_is_the_default():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _prefix()
    a, aks, avs = to_fp8_paged(pp)
    b, bks, bvs = to_fp8_paged(pp, granularity="tensor")
    assert (aks, avs) == (bks, bvs)
    assert torch.equal(a.k.view(torch.uint8), b.k.view(torch.uint8))
    assert torch.equal(a.v.view(torch.uint8), b.v.view(torch.uint8))


def test_to_fp8_paged_rejects_unknown_granularity():
    from sibylkv.kv_fp8 import to_fp8_paged
    with pytest.raises(ValueError, match="granularity"):
        to_fp8_paged(_prefix(), granularity="channel")


@needs_fp8
def test_to_fp8_paged_token_head_scales_shape_and_values():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _prefix()                                                    # P=70, page 16: 5 pages, 10 real in the last
    q, k_sf, v_sf = to_fp8_paged(pp, granularity="token_head")
    num_pages, page, hkv, d = pp.k.shape
    assert q.k.dtype == q.v.dtype == FP8 and q.k.shape == pp.k.shape and q.v.shape == pp.v.shape
    assert q.page == pp.page and q.length == pp.length
    for sf, ref in ((k_sf, pp.k), (v_sf, pp.v)):
        assert sf.dtype == torch.float32 and sf.shape == (num_pages, page, hkv)
        assert sf.is_contiguous() and sf.device == ref.device
        want = ref.float().abs().amax(-1) / 448
        flat_sf, flat_want = sf.view(-1, hkv), want.view(-1, hkv)
        real = pp.length
        assert torch.allclose(flat_sf[:real], flat_want[:real], rtol=1e-6, atol=0)
        assert (flat_sf[real:] == 1.0).all()                         # padded tail slots
    for x, sf, ref in ((q.k, k_sf, pp.k), (q.v, v_sf, pp.v)):
        # every real (token, head) row's largest |value| lands on 448
        top = x.float().abs().amax(-1).view(-1, hkv)[: pp.length]
        assert (top == 448.0).all()
        deq = x.float() * sf[..., None]
        assert torch.isfinite(deq).all()
        assert ((deq - ref.float()).abs() <= ref.float().abs() / 16 + sf[..., None] * 2 ** -6).all()


@needs_fp8
def test_to_fp8_paged_token_head_zero_rows_get_unit_scale():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _prefix()
    k = pp.k.clone()
    k[0, 3, 1] = 0                                                    # one all-zero (token, head) row
    k[2] = 0                                                          # one all-zero page
    q, k_sf, v_sf = to_fp8_paged(PagedPrefix(k, pp.v, pp.page, pp.length), granularity="token_head")
    assert k_sf[0, 3, 1] == 1.0 and (k_sf[2] == 1.0).all()
    assert torch.isfinite(q.k.float()).all() and (q.k[0, 3, 1].float() == 0).all() and (q.k[2].float() == 0).all()
    assert torch.isfinite(k_sf).all() and torch.isfinite(v_sf).all() and (k_sf > 0).all() and (v_sf > 0).all()


@needs_fp8
def test_scale_bytes_counts_token_head_scales_only():
    from sibylkv.kv_fp8 import scale_bytes, to_fp8_paged
    pp = _prefix()
    assert scale_bytes(*to_fp8_paged(pp)[1:]) == 0
    num_pages, page, hkv, _ = pp.k.shape
    assert scale_bytes(*to_fp8_paged(pp, granularity="token_head")[1:]) == 2 * num_pages * page * hkv * 4

def _outlier_prefix(device="cpu", P=1000, page=16, hkv=2, d=128, seed=0, mag=3e4):
    """Random K/V with a few huge-magnitude tokens (all in pages 0-1), the per-tensor-scale failure mode."""
    g = torch.Generator(device=device).manual_seed(seed)
    K = torch.randn(hkv, P, d, device=device, generator=g)
    V = torch.randn(hkv, P, d, device=device, generator=g)
    for t in (3, 7, 20):
        K[:, t] *= mag
        V[:, t] *= mag
    return PagedPrefix.from_dense(K.bfloat16(), V.bfloat16(), page)


@needs_fp8
def test_token_head_dequant_error_beats_per_tensor_with_outlier_tokens():
    from sibylkv.kv_fp8 import to_fp8_paged
    pp = _outlier_prefix()
    qt, kst, vst = to_fp8_paged(pp)
    qh, ksh, vsh = to_fp8_paged(pp, granularity="token_head")
    body = slice(2, None)                                             # pages without the outliers
    for xt, st, xh, sh, ref in ((qt.k, kst, qh.k, ksh, pp.k), (qt.v, vst, qh.v, vsh, pp.v)):
        err_t = (xt.float() * st - ref.float())[body].abs().mean()
        err_h = (xh.float() * sh[..., None] - ref.float())[body].abs().mean()
        assert err_h < err_t / 4


def test_flashinfer_baselines_rejects_unknown_kv_dtype():
    from sibylkv.baselines import FlashInferBaselines
    with pytest.raises(ValueError, match="kv_dtype"):
        FlashInferBaselines(_prefix(), 2, 4, 0.1, kv_dtype="int4")


def _gpu_case(seed=0, zero_pages=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    P, page, n, hq, hkv, d = 4133, 64, 8, 28, 4, 128
    K = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    V = torch.randn(hkv, P, d, device="cuda", generator=g).bfloat16()
    if zero_pages:                                                             # some all-zero and all-equal pages
        K[:, : 2 * page] = 0
        V[:, : 2 * page] = 0
        K[:, 2 * page: 4 * page] = 0.5
        V[:, 2 * page: 4 * page] = 0.5
    pp = PagedPrefix.from_dense(K, V, page)
    sel = torch.rand(n, pp.num_pages, device="cuda", generator=g) < 0.2
    sel[0, -1] = True                                                          # the partial last page is in
    sel[:, :4] = True
    q = torch.randn(n, hq, d, device="cuda", generator=g).bfloat16()
    return pp, sel, q, n, hq, d


def _fp8_vs_bf16(plan, pp, sel, q, n, hq, d, kv_dtypes=("bf16", "fp8")):
    from sibylkv.baselines import FlashInferBaselines
    out = {}
    for kv in kv_dtypes:
        fi = FlashInferBaselines(pp, n, hq, d ** -0.5, kv_dtype=kv)
        name = plan(fi, sel)
        out[kv] = fi.run(getattr(fi, name), q)
    return out


def _plan_union(fi, sel):
    fi.plan_shared_union(sel)
    return "shared_union"


def _plan_shared(fi, sel):
    fi.plan_shared()
    return "shared"


def _plan_sparse(fi, sel):
    fi.plan_per_request_sparse(sel)
    return "per_request_sparse"


@needs_fi
@needs_fp8
@pytest.mark.parametrize("plan", [_plan_union, _plan_shared, _plan_sparse], ids=["shared_union", "shared",
                                                                                 "per_request_sparse"])
def test_fp8_flashinfer_close_to_bf16(plan):
    pytest.importorskip("flashinfer")
    pp, sel, q, n, hq, d = _gpu_case()
    o = _fp8_vs_bf16(plan, pp, sel, q, n, hq, d)
    (ob, lb), (of, lf) = o["bf16"], o["fp8"]
    assert of.dtype == torch.float32 and of.shape == (n, hq, d)
    assert (of - ob).abs().max().item() <= 5e-2
    assert (lf - lb).abs().max().item() <= 5e-2                                # k_scale folded into the logits


@needs_fi
@needs_fp8
def test_fp8_shared_union_close_to_union_decode():
    pytest.importorskip("flashinfer")
    from sibylkv.kernels.union_decode import union_decode
    pp, sel, q, n, hq, d = _gpu_case(seed=1)
    o = _fp8_vs_bf16(_plan_union, pp, sel, q, n, hq, d)
    want, _ = union_decode(q, pp, sel, scale=d ** -0.5, attend="union")
    assert (o["fp8"][0] - want.float()).abs().max().item() <= 5e-2


@needs_fi
@needs_fp8
def test_fp8_zero_and_constant_pages_stay_finite():
    pytest.importorskip("flashinfer")
    pp, sel, q, n, hq, d = _gpu_case(zero_pages=True)
    o = _fp8_vs_bf16(_plan_union, pp, sel, q, n, hq, d)
    assert torch.isfinite(o["fp8"][0]).all() and torch.isfinite(o["fp8"][1]).all()
    assert (o["fp8"][0] - o["bf16"][0]).abs().max().item() <= 5e-2


@needs_fi
@needs_fp8
@pytest.mark.parametrize("plan", [_plan_union, _plan_shared, _plan_sparse], ids=["shared_union", "shared",
                                                                                 "per_request_sparse"])
def test_fp8_token_head_flashinfer_close_to_bf16(plan):
    pytest.importorskip("flashinfer")
    pp, sel, q, n, hq, d = _gpu_case()
    o = _fp8_vs_bf16(plan, pp, sel, q, n, hq, d, kv_dtypes=("bf16", "fp8_token_head"))
    (ob, lb), (of, lf) = o["bf16"], o["fp8_token_head"]
    assert of.dtype == torch.float32 and of.shape == (n, hq, d)
    assert (of - ob).abs().max().item() <= 5e-2
    assert (lf - lb).abs().max().item() <= 5e-2                                # per-token k_sf applied in the logits


@needs_fi
@needs_fp8
def test_fp8_token_head_shared_union_close_to_union_decode():
    pytest.importorskip("flashinfer")
    from sibylkv.kernels.union_decode import union_decode
    pp, sel, q, n, hq, d = _gpu_case(seed=1)
    o = _fp8_vs_bf16(_plan_union, pp, sel, q, n, hq, d, kv_dtypes=("fp8_token_head",))
    want, _ = union_decode(q, pp, sel, scale=d ** -0.5, attend="union")
    assert (o["fp8_token_head"][0] - want.float()).abs().max().item() <= 5e-2


@needs_fi
@needs_fp8
@pytest.mark.parametrize("plan", [_plan_union, _plan_sparse], ids=["shared_union", "per_request_sparse"])
def test_fp8_token_head_beats_per_tensor_with_outlier_tokens(plan):
    """A few huge-magnitude tokens set the per-tensor scale and crush every other token into e4m3's subnormal
    range; per-(token, head) scales do not care. The outlier pages are left unselected so the attention output
    itself is ordinary, and only the quantization of the rest differs."""
    pytest.importorskip("flashinfer")
    n, hq, d = 8, 28, 128
    pp = _outlier_prefix(device="cuda", P=4133, page=64, hkv=4, d=d, seed=2)
    g = torch.Generator(device="cuda").manual_seed(3)
    sel = torch.rand(n, pp.num_pages, device="cuda", generator=g) < 0.3
    sel[:, 0] = False                                                          # the outlier page
    sel[:, 1:3] = True
    q = torch.randn(n, hq, d, device="cuda", generator=g).bfloat16()
    o = _fp8_vs_bf16(plan, pp, sel, q, n, hq, d, kv_dtypes=("bf16", "fp8", "fp8_token_head"))
    ob = o["bf16"][0]
    err_t = (o["fp8"][0] - ob).abs().max().item()
    err_h = (o["fp8_token_head"][0] - ob).abs().max().item()
    assert torch.isfinite(o["fp8_token_head"][0]).all() and torch.isfinite(o["fp8_token_head"][1]).all()
    assert err_h < err_t, (err_h, err_t)
    assert err_h <= 5e-2
