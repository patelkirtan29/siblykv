"""CPU tests for the measured cost model (sibylkv.cost_model, scripts/fit_cost_model.py)."""
import csv
import importlib.util
import json
import math
import pathlib

import pytest

from sibylkv import cost_model as CM
from sibylkv.cost_model import CostModel, ExtrapolationError

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAYERS = 28
LENGTHS = (65536, 131072, 262144)
SIBLINGS = (4, 8, 16, 32)
OVERLAPS = {"low": 0.4, "mid": 0.2, "high": 0.05}      # private fraction per extra sibling -> union factor
BUDGET = {65536: 32, 131072: 64, 262144: 128}            # pages per sibling (k = 1/32, page 64)

# ground truth per layer (ms): selection, attention, communication
TRUE = dict(s0=0.04, s1=1.0e-7, s2=1.5e-8, a0=0.05, a1=2.0e-4, a2=1.0e-5, c0=0.08, c1=0.03, c2=0.0002)


def true_ms(L, n, union, d, rho=1.0, t=TRUE):
    u = union * (rho if d > 1 else 1.0) / d
    sel = t["s0"] + t["s1"] * L / d + t["s2"] * n * L / d
    att = t["a0"] + t["a1"] * u + t["a2"] * n * u
    payload_kb = n * 28 * 129 * 4 / 1024
    comm = (t["c0"] + t["c1"] * math.log2(d) + t["c2"] * payload_kb) if d > 1 else 0.0
    return sel, att, comm


def xrows(worlds=(1, 2), precisions=("bf16",), method="sibyl_fi_union", gpu="NVIDIA H100 80GB HBM3",
          rho=1.0, layers=(0, 13, 27)):
    """Crossover-schema rows (the shared interface), one per (precision, d, L, n, overlap, layer)."""
    rows = []
    for p in precisions:
        for d in worlds:
            for L in LENGTHS:
                for n in SIBLINGS:
                    for mode, priv in OVERLAPS.items():
                        for li, layer in enumerate(layers):
                            uf = 1 + (n - 1) * priv * (1 + 0.1 * li)
                            union = round(BUDGET[L] * uf)
                            sel, att, comm = true_ms(L, n, union, d, rho)
                            if p != "bf16":
                                att *= 0.6
                            rows.append(dict(gpu=gpu, world=d, prefix_len=L, siblings=n, kv_dtype=p, method=method,
                                             overlap_mode=mode, union_pages=union, union_factor=uf,
                                             select_ms=sel, attn_ms=att, comm_ms=comm, total_ms=sel + att + comm,
                                             graphs="yes", layer=layer, page=64))
    return rows


# ------------------------------------------------------------------------------------------------ fit / predict

def test_fit_recovers_noise_free_model_and_scales_to_all_layers():
    m = CostModel.fit(xrows(worlds=(1, 2, 4)))
    for L, n, union, d in [(131072, 8, 200, 1), (262144, 32, 900, 2), (65536, 4, 50, 4), (200000, 16, 400, 2)]:
        exp = sum(true_ms(L, n, union, d)) * LAYERS
        got = m.predict_ms(L, n, union, "bf16", d)
        assert got == pytest.approx(exp, rel=0.02), (L, n, union, d)
    assert m.num_layers == LAYERS and m.method == "sibyl_fi_union"


def test_predict_refuses_unfitted_world_size():
    """Review Focus 2: d=4 with only d in {1, 2} rows must raise, not silently extrapolate."""
    m = CostModel.fit(xrows(worlds=(1, 2)))
    assert m.fitted_worlds("bf16") == [1, 2]
    with pytest.raises(ExtrapolationError, match="d=4"):
        m.predict_ms(131072, 8, 200, "bf16", 4)
    with pytest.warns(UserWarning, match="extrapolat"):
        v = m.predict_ms(131072, 8, 200, "bf16", 4, allow_extrapolate=True)
    assert math.isfinite(v) and v > 0


def test_predict_refuses_split_without_any_communication_rows():
    m = CostModel.fit(xrows(worlds=(1,)))
    assert m.predict_ms(131072, 8, 200, "bf16", 1) > 0
    with pytest.raises(ExtrapolationError, match="communication"):
        m.predict_ms(131072, 8, 200, "bf16", 2)


def test_per_precision_parameters_and_unknown_precision():
    rows = xrows(worlds=(1, 2)) + xrows(worlds=(1,), precisions=("fp8_token_head",))
    m = CostModel.fit(rows)
    assert sorted(m.precisions) == ["bf16", "fp8_token_head"]
    bf = m.predict_ms(262144, 16, 500, "bf16", 1)
    fp = m.predict_ms(262144, 16, 500, "fp8_token_head", 1)
    assert fp < bf                                    # fp8 attention is 0.6x in the synthetic truth
    with pytest.raises(ExtrapolationError):           # fp8 has no split rows (quantized split is baseline only)
        m.predict_ms(262144, 16, 500, "fp8_token_head", 2)
    with pytest.raises(KeyError, match="int4"):
        m.predict_ms(262144, 16, 500, "int4", 1)


def test_imbalance_factor_is_fitted_from_per_shard_unions():
    rows = xrows(worlds=(1, 2), rho=1.6)
    for r in rows:
        if r["world"] == 2:
            big = round(r["union_pages"] * 1.6 / 2)
            r["union_pages_per_shard"] = f"{r['union_pages'] - big}/{big}"
    m = CostModel.fit(rows)
    assert m.params["bf16"].imbalance[2] == pytest.approx(1.6, rel=0.02)
    exp = sum(true_ms(262144, 32, 900, 2, rho=1.6)) * LAYERS
    assert m.predict_ms(262144, 32, 900, "bf16", 2) == pytest.approx(exp, rel=0.03)


def test_fit_selects_method_and_gpu():
    rows = xrows(method="sibyl_fi_union") + xrows(method="sibyl")
    assert CostModel.fit(rows).method == "sibyl_fi_union"            # plan default when several are present
    assert CostModel.fit(rows, method="sibyl").method == "sibyl"
    with pytest.raises(ValueError, match="method"):
        CostModel.fit(xrows(method="a") + xrows(method="b"))
    mixed = xrows() + xrows(gpu="NVIDIA RTX A5000")
    with pytest.raises(ValueError, match="gpu"):
        CostModel.fit(mixed)
    assert CostModel.fit(mixed, gpu="a5000").gpu == "rtx_a5000"
    with pytest.raises(ValueError, match="no rows"):
        CostModel.fit(xrows(), method="nope")


def test_json_roundtrip(tmp_path):
    m = CostModel.fit(xrows(worlds=(1, 2)))
    d = m.to_json()
    json.dumps(d)
    p = tmp_path / "c.json"
    m.to_json(p)
    for src in (d, json.dumps(d), p, str(p)):
        m2 = CostModel.from_json(src)
        assert m2.predict_ms(131072, 8, 200, "bf16", 2) == pytest.approx(m.predict_ms(131072, 8, 200, "bf16", 2))
        assert m2.fitted_worlds("bf16") == [1, 2]
        with pytest.raises(ExtrapolationError):
            m2.predict_ms(131072, 8, 200, "bf16", 4)


# ------------------------------------------------------------------------------------------------ validate / holdout

def test_validate_reports_mape_per_d_and_crossover_agreement():
    rows = xrows(worlds=(1, 2))
    m = CostModel.fit(rows)
    v = m.validate(rows)
    assert v["mape"] < 0.01 and set(v["per_d_mape"]) == {1, 2}
    assert v["crossover_agreement"] == 1.0
    cells = v["cells"]
    assert len(cells) == len(LENGTHS) * len(SIBLINGS) * len(OVERLAPS)
    c = cells[0]
    for k in ("prefix_len", "siblings", "overlap", "precision", "measured_ms", "predicted_ms",
              "winner_measured", "winner_predicted", "agree"):
        assert k in c
    # measured cell step = num_layers * mean over sampled layers
    one = [r for r in rows if (r["prefix_len"], r["siblings"], r["overlap_mode"], r["world"]) ==
           (c["prefix_len"], c["siblings"], c["overlap"], 1)]
    assert c["measured_ms"][1] == pytest.approx(LAYERS * sum(r["total_ms"] for r in one) / len(one))
    # both winners occur in the truth, so the check is not trivially "always d=1"
    assert {c["winner_measured"] for c in cells} == {1, 2}


def test_validate_skips_unfitted_d_instead_of_extrapolating():
    m = CostModel.fit(xrows(worlds=(1, 2)))
    v = m.validate(xrows(worlds=(1, 2, 4)))
    assert set(v["per_d_mape"]) == {1, 2}
    assert v["skipped"]["unfitted"] == len(xrows(worlds=(4,)))


def test_validate_flags_wrong_crossover():
    rows = xrows(worlds=(1, 2))
    m = CostModel.fit(rows)
    flipped = [dict(r, total_ms=r["total_ms"] * (0.3 if r["world"] == 2 else 1.0)) for r in rows]
    v = m.validate(flipped)
    assert v["crossover_agreement"] < 1.0


def test_holdout_split_by_length_sibling_cells():
    rows = xrows(worlds=(1, 2))
    tr, te = CM.split_holdout(rows, 0.25, seed=3)
    cell = lambda r: (int(r["prefix_len"]), int(r["siblings"]))  # noqa: E731
    assert not ({cell(r) for r in tr} & {cell(r) for r in te})
    assert len({cell(r) for r in te}) == 3                       # 25% of 12 cells
    assert len(tr) + len(te) == len(rows)
    assert CM.split_holdout(rows, 0.25, seed=3)[1] == te         # deterministic
    assert CM.split_holdout(rows, 0.0, seed=3) == (rows, [])
    m = CostModel.fit(tr)
    assert m.validate(te)["mape"] < 0.02


# ------------------------------------------------------------------------------------------------ existing CSVs

KERNEL_ROW = dict(gpu="NVIDIA RTX A5000", setting="shared_blk~0.1@k0.03125_b64", page="64", topk="8126",
                  prefix_len="260043", siblings="4", layer="0", pages_per_sibling="922.5", union_pages="1057",
                  num_pages="4064", select="pages", method="sibyl_fi_union", graphs="yes", select_ms="0.1195",
                  attn_ms="0.2265", attn_iqr="", total_ms="0.346")
SHARDED_ROW = dict(gpu="NVIDIA_RTX_A5000", world="2", backend="nccl", setting="shared_blk~0.1@k0.03125_b64",
                   page="64", topk="8126", prefix_len="260043", siblings="4", layer="0", num_pages="4064",
                   union_pages="1057", union_pages_per_shard="81/976", selected_pages_per_shard="174/3516",
                   payload_bytes="57792", collective="allgather", local_ms="0.1479", local_ms_max="0.3248",
                   comm_ms="0.2026", merge_ms="0.0048", total_ms="0.3552", unsharded_ms="0.3817",
                   fused_merge="yes", graphs="yes", select="pages", select_ms="0.0803", select_comm_ms="0.2506",
                   unsharded_select_ms="0.1185", e2e_speedup="0.729")


def test_normalize_existing_bench_kernels_row():
    (r,) = CM.normalize_rows([KERNEL_ROW])
    assert r["gpu"] == "rtx_a5000" and r["world"] == 1 and r["kv_dtype"] == "bf16"
    assert r["overlap_mode"] == "recorded" and r["overlap"] == "recorded:shared_blk~0.1@k0.03125_b64"
    assert r["union_factor"] == pytest.approx(1057 / 922.5)
    assert r["comm_ms"] == 0.0 and r["total_ms"] == pytest.approx(0.346)


def test_normalize_existing_bench_sharded_row_adds_selection_and_unsharded_pair():
    rows = CM.normalize_rows([SHARDED_ROW])
    two = [r for r in rows if r["world"] == 2]
    one = [r for r in rows if r["world"] == 1]
    assert len(two) == 1 and len(one) == 1
    t = two[0]
    assert t["method"] == "sibyl"                      # bench_sharded's default before --method existed
    assert t["gpu"] == "rtx_a5000"
    # full step incl. selection = (unsharded select + attention) / e2e_speedup
    assert t["total_ms"] == pytest.approx((0.1185 + 0.3817) / 0.729, rel=1e-3)
    assert t["attn_ms"] == pytest.approx(0.3248)
    assert t["comm_ms"] == pytest.approx(t["total_ms"] - 0.0803 - 0.3248)
    assert t["shard_union_max"] == 976
    assert t["union_factor"] == pytest.approx(1057 / ((174 + 3516) / 4))
    assert one[0]["total_ms"] == pytest.approx(0.1185 + 0.3817)
    # task A's step_ms (whole step, max over ranks) wins over the e2e_speedup reconstruction
    t2 = CM.normalize_rows([dict(SHARDED_ROW, step_ms="0.7")])[0]
    assert t2["world"] == 2 and t2["total_ms"] == pytest.approx(0.7)
    # reduce_scatter rows do not duplicate the unsharded pair
    rs = CM.normalize_rows([dict(SHARDED_ROW, collective="reduce_scatter")])
    assert [r["world"] for r in rs] == [2]


def test_normalize_skips_sharded_rows_without_selection_timing():
    row = dict(SHARDED_ROW, select="none", select_ms="", select_comm_ms="", unsharded_select_ms="",
               e2e_speedup="")
    with pytest.warns(UserWarning, match="selection"):
        assert CM.normalize_rows([row]) == []


def test_filter_rows_defaults():
    rows = CM.normalize_rows([KERNEL_ROW, dict(KERNEL_ROW, graphs="no"), dict(KERNEL_ROW, page="16"),
                              dict(KERNEL_ROW, select="tokens"), SHARDED_ROW,
                              dict(SHARDED_ROW, collective="reduce_scatter")])
    kept = CM.filter_rows(rows)
    assert len(kept) == 3          # kernel row, sharded allgather d=2 row, its unsharded d=1 pair


# ------------------------------------------------------------------------------------------------ script

def _load_script():
    spec = importlib.util.spec_from_file_location("fit_cost_model", ROOT / "scripts" / "fit_cost_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_fits_validates_and_prints_crossover(tmp_path, capsys):
    rows = xrows(worlds=(1, 2), gpu="NVIDIA H100 80GB HBM3")
    p = tmp_path / "h100_w12.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "cost.json"
    rc = _load_script().main(["--csv", str(tmp_path / "*.csv"), "--gpu", "h100", "--holdout", "0.25",
                              "--seed", "1", "--out", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "MAPE" in text and "crossover" in text.lower() and "262144" in text
    saved = json.loads(out.read_text())
    m = CostModel.from_json(saved)
    assert m.gpu == "h100_80gb_hbm3" and m.fitted_worlds("bf16") == [1, 2]
    assert saved["validation"]["holdout"]["mape"] < 0.02


# ------------------------------------------------------------------------------------------------ per-d communication

def _steep_d4_rows():
    """d=2: flat communication; d=4: communication grows steeply with n (A5000 x4 over PCIe)."""
    comm = {2: (0.30, 0.0), 4: (0.25, 0.03)}
    rows = xrows(worlds=(1, 2, 4))
    for r in rows:
        if r["world"] > 1:
            c0, cn = comm[r["world"]]
            r["comm_ms"] = c0 + cn * r["siblings"]
            r["total_ms"] = r["select_ms"] + r["attn_ms"] + r["comm_ms"]
    return rows, comm


def test_per_world_communication_terms_hold_out_crossover():
    rows, comm = _steep_d4_rows()
    for seed in range(4):
        tr, te = CM.split_holdout(rows, 0.25, seed=seed)
        v = CostModel.fit(tr).validate(te)
        assert v["crossover_agreement"] == 1.0 and v["mape"] < 0.02, seed
        assert v["crossover_regret"]["max"] == pytest.approx(0.0, abs=1e-9)
    m = CostModel.fit(rows)
    coef = m.params["bf16"].coef
    assert coef["comm_n@d4"] == pytest.approx(comm[4][1], rel=0.05)
    assert coef["comm_n@d2"] == pytest.approx(0.0, abs=2e-3)
    # all three winners occur, so the per-d terms matter
    assert {c["winner_measured"] for c in m.validate(rows)["cells"]} >= {1, 2}


def test_extrapolated_world_borrows_largest_fitted_communication():
    rows, _ = _steep_d4_rows()
    m = CostModel.fit(rows)
    with pytest.raises(ExtrapolationError, match="d=8"):
        m.predict_ms(262144, 32, 900, "bf16", 8)
    with pytest.warns(UserWarning):
        p8 = m.predict_ms(262144, 32, 900, "bf16", 8, allow_extrapolate=True)
    comm4 = m.params["bf16"].coef["comm_fixed@d4"] + 32 * m.params["bf16"].coef["comm_n@d4"]
    assert p8 > LAYERS * comm4


def test_validate_reports_regret_and_decisive_agreement():
    rows = xrows(worlds=(1, 2))
    m = CostModel.fit(rows)
    v = m.validate(rows)
    assert v["crossover_regret"]["max"] == pytest.approx(0.0, abs=1e-9)
    assert v["decisive_agreement"] == 1.0 and v["n_decisive_cells"] <= v["n_crossover_cells"]
    flipped = [dict(r, total_ms=r["total_ms"] * (0.3 if r["world"] == 2 else 1.0)) for r in rows]
    vf = m.validate(flipped)
    assert vf["crossover_regret"]["max"] > 0 and all("regret" in c for c in vf["cells"])


def test_crossover_rows_prefer_step_ms():
    (r,) = CM.normalize_rows([dict(gpu="NVIDIA RTX A5000", world="4", prefix_len="131072", siblings="8",
                                   kv_dtype="bf16", method="sibyl_fi_union", overlap_mode="low",
                                   union_pages="300", union_factor="2.3", select_ms="0.05", attn_ms="0.1",
                                   comm_ms="0.4", total_ms="0.3", step_ms="0.55", graphs="yes")])
    assert r["world"] == 4 and r["total_ms"] == pytest.approx(0.55) and r["overlap"] == "low"
