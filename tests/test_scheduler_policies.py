"""CPU tests for honest KV bytes, the accuracy table, "does not fit" handling and scripts/scheduler_policies.py."""
import dataclasses
import importlib.util
import json
import math
import pathlib

import pytest
import torch

from sibylkv.quant import BYTES_PER_ELEM, EFFECTIVE_BITS, PRECISIONS, fake_quant
from sibylkv.scheduler import (A5000_X2, A5000_X4, QWEN25_7B_1M, AlwaysOneGPU, AlwaysSplit, DoesNotFit,
                               GroupFeatures, Scheduler, UniformQuant, load_accuracy_table, min_shards)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_effective_bits_include_scales():
    assert {p: EFFECTIVE_BITS[p] for p in ("bf16", "fp8", "int4")} == {"bf16": 16.0, "fp8": 8.25, "int4": 4.5}
    assert set(EFFECTIVE_BITS) == set(PRECISIONS)
    # fp8: 128 x 8 bits + one fp32 scale per head vector; int4: 32 x 4 bits + one fp16 scale per group
    assert EFFECTIVE_BITS["fp8"] == (128 * 8 + 32) / 128
    assert EFFECTIVE_BITS["int4"] == (32 * 4 + 16) / 32
    assert BYTES_PER_ELEM == {p: EFFECTIVE_BITS[p] / 8 for p in PRECISIONS}


def test_qwen_kv_bytes_and_measured_256k_fit():
    """Qwen2.5-7B-1M: 28 layers x 4 KV heads x 128 -> 57344 B/token in BF16. Measured: 256K BF16 needed
    4 RTX A5000s; 2 ran out of memory."""
    assert QWEN25_7B_1M.kv_bytes_per_token("bf16") == 2 * 28 * 4 * 128 * 2
    assert QWEN25_7B_1M.kv_bytes_per_token("fp8") == 2 * 28 * 4 * 128 * 1.03125
    g = GroupFeatures(n_siblings=16, prefix_len=256 * 1024)
    assert min_shards(g, QWEN25_7B_1M, A5000_X2, "bf16") is None
    assert min_shards(g, QWEN25_7B_1M, A5000_X4, "bf16") == 4
    assert A5000_X4.num_gpus == 4 and A5000_X4.gpu_mem_bytes == 24e9


@pytest.mark.parametrize("head_dim", [48, 100])
def test_int4_group_must_divide_head_dim(head_dim):
    x = torch.randn(2, 3, head_dim)
    with pytest.raises(ValueError, match="group"):
        fake_quant(x, "int4")
    # bf16 / fp8 do not group, so any head_dim works
    for p in ("bf16", "fp8"):
        assert fake_quant(x, p).shape == x.shape
    assert fake_quant(torch.randn(2, 64), "int4").shape == (2, 64)


def test_scheduler_never_picks_unmeasured_precision():
    # 256K on 2 A5000s: only quantized KV fits; int4 unmeasured, fp8 measured -> fp8 even though int4 is cheaper
    g = GroupFeatures(n_siblings=16, prefix_len=256 * 1024, accuracy_drop={"bf16": 0.0, "fp8": 0.2})
    for obj in ("latency", "gpu_time"):
        dec = Scheduler(QWEN25_7B_1M, A5000_X2, obj).decide(g)
        assert dec.precision == "fp8", dec
    for P in (32 * 1024, 128 * 1024, 256 * 1024, 1024 * 1024):
        g = GroupFeatures(n_siblings=8, prefix_len=P, accuracy_drop={"bf16": 0.0, "int4": 0.1})
        for obj in ("latency", "gpu_time"):
            try:
                dec = Scheduler(QWEN25_7B_1M, A5000_X4, obj).decide(g)
            except DoesNotFit:
                continue
            assert dec.precision in g.accuracy_drop
        assert all(p in g.accuracy_drop for _, p, _ in Scheduler(QWEN25_7B_1M, A5000_X4).candidates(g))


def test_does_not_fit_is_reported_not_crashed():
    g = GroupFeatures(n_siblings=16, prefix_len=4 * 1024 * 1024,
                      accuracy_drop={"bf16": 0.0, "fp8": 0.2, "int4": 0.5})
    policies = [Scheduler(QWEN25_7B_1M, A5000_X2, "latency"), Scheduler(QWEN25_7B_1M, A5000_X2, "gpu_time"),
                AlwaysOneGPU(QWEN25_7B_1M, A5000_X2), AlwaysSplit(QWEN25_7B_1M, A5000_X2),
                UniformQuant("fp8", model=QWEN25_7B_1M, cluster=A5000_X2)]
    for pol in policies:
        with pytest.raises(DoesNotFit, match="does not fit"):
            pol.decide(g)
    # budget rules everything out except bf16, which does not fit
    g2 = GroupFeatures(n_siblings=16, prefix_len=256 * 1024,
                       accuracy_drop={"bf16": 0.0, "fp8": 3.0}, accuracy_budget=1.0)
    with pytest.raises(DoesNotFit):
        Scheduler(QWEN25_7B_1M, A5000_X2).decide(g2)
    assert issubclass(DoesNotFit, RuntimeError)  # older callers catch RuntimeError


def test_load_accuracy_table(tmp_path):
    p = tmp_path / "acc.json"
    p.write_text(json.dumps({"_meta": {"source": "x"}, "bf16": {"needle_drop": 0, "kl": 0.0},
                             "fp8": {"needle_drop": 0.4, "kl": 0.01}}))
    assert load_accuracy_table(p) == {"bf16": 0.0, "fp8": 0.4}
    p.write_text(json.dumps({"fp9": {"needle_drop": 1}}))
    with pytest.raises(ValueError, match="fp9"):
        load_accuracy_table(p)
    p.write_text(json.dumps({"fp8": {"kl": 0.01}}))
    with pytest.raises(ValueError, match="needle_drop"):
        load_accuracy_table(p)


def _load_script():
    spec = importlib.util.spec_from_file_location("scheduler_policies", ROOT / "scripts" / "scheduler_policies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_policies_script_end_to_end(tmp_path, capsys):
    c = dataclasses.replace(A5000_X2, select_fixed_s=5e-5, select_per_sibling_s=3e-6, attn_fixed_s=6e-5,
                            fetch_bw=250e9, merge_fixed_s=2.5e-4)
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"gpu": "Fake GPU", "model": "qwen25_7b_1m", "cluster_preset": "a5000x2",
                               "cluster": dataclasses.asdict(c),
                               "grid": {"topk": 4096, "measured_overlap": {"16": 0.9}}}))
    acc = tmp_path / "acc.json"
    acc.write_text(json.dumps({"bf16": {"needle_drop": 0.0, "kl": 0.0}, "fp8": {"needle_drop": 0.3, "kl": 0.01},
                               "int4": {"needle_drop": 2.5, "kl": 0.2}}))
    out = tmp_path / "pol.json"
    mod = _load_script()
    res = mod.main(["--fit", str(fit), "--accuracy", str(acc), "--workload", "32768:4,262144:2,4194304:1",
                    "--siblings", "16", "--cluster", "a5000x4", "--budget", "1.0", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "does not fit" in printed
    data = json.loads(out.read_text())
    assert data == res
    assert set(data) >= {"fit", "accuracy", "accuracy_drop", "workload", "siblings", "cluster", "budget",
                         "policies"}
    assert data["cluster"]["num_gpus"] == 4 and data["cluster"]["fetch_bw"] == 250e9
    names = ["scheduler-latency", "scheduler-gpu_time", "always-1gpu", "always-split-bf16", "uniform-fp8",
             "uniform-int4"]
    assert list(data["policies"]) == names
    for name in names:
        pol = data["policies"][name]
        assert set(pol) >= {"rows", "totals"}
        assert [r["prefix_len"] for r in pol["rows"]] == [32768, 262144, 4194304]
        for r in pol["rows"]:
            assert set(r) >= {"prefix_len", "count", "fits", "shards", "precision", "est_ms_per_step",
                              "gpu_ms_per_step", "accuracy_drop"}
        assert set(pol["totals"]) >= {"groups", "groups_not_fit", "mean_gpu_ms_per_step", "mean_accuracy_drop"}
        assert pol["totals"]["groups"] == 7
        assert not pol["rows"][-1]["fits"]                   # 4M tokens fit nowhere
        assert pol["totals"]["groups_not_fit"] >= 1
    sched = data["policies"]["scheduler-gpu_time"]
    assert all(r["precision"] in ("bf16", "fp8") for r in sched["rows"] if r["fits"])  # int4 over budget
    assert sched["totals"]["mean_accuracy_drop"] <= 1.0
    split = data["policies"]["always-split-bf16"]["rows"]
    assert split[0]["shards"] == 4 and split[0]["precision"] == "bf16"
    assert data["policies"]["uniform-int4"]["rows"][0]["accuracy_drop"] == 2.5
    one = data["policies"]["always-1gpu"]["rows"]
    assert one[0]["shards"] == 1 and not one[1]["fits"]       # 256K bf16/fp8 need >1 GPU; int4 over budget
    t = sched["totals"]
    fits = [r for r in sched["rows"] if r["fits"]]
    n = sum(r["count"] for r in fits)
    assert math.isclose(t["mean_gpu_ms_per_step"], sum(r["gpu_ms_per_step"] * r["count"] for r in fits) / n)


def test_bits_override_changes_bytes(tmp_path):
    import importlib.util
    import pathlib as _p
    from sibylkv import quant
    spec = importlib.util.spec_from_file_location("scheduler_policies",
                                                  _p.Path(__file__).resolve().parents[1] / "scripts" / "scheduler_policies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.parse_args(["--fit", "f.json", "--accuracy", "a.json", "--bits", "fp8:9.08"])
    assert a.bits == "fp8:9.08"
    saved = dict(quant.BYTES_PER_ELEM), dict(quant.EFFECTIVE_BITS)
    try:
        for part in a.bits.split(","):
            name, bits = part.split(":")
            quant.EFFECTIVE_BITS[name] = float(bits); quant.BYTES_PER_ELEM[name] = float(bits) / 8
        from sibylkv.scheduler import QWEN25_7B_1M
        assert QWEN25_7B_1M.kv_bytes_per_token("fp8") == 2 * 28 * 4 * 128 * 9.08 / 8
    finally:
        quant.BYTES_PER_ELEM.clear(); quant.BYTES_PER_ELEM.update(saved[0])
        quant.EFFECTIVE_BITS.clear(); quant.EFFECTIVE_BITS.update(saved[1])


def test_page_level_candidates_cost_less_to_exchange():
    """Page-level selection exchanges per-sibling page candidates (8 B per page), not token candidates (12 B per
    token): splitting a long prefix must not be charged megabytes per layer."""
    from sibylkv.scheduler import QWEN25_7B_1M, A5000_X4, GroupFeatures, step_cost
    tok = GroupFeatures(n_siblings=16, prefix_len=262144, topk=31181, overlap=0.9)
    pag = GroupFeatures(n_siblings=16, prefix_len=262144, topk=31181, overlap=0.9, page=64)
    split_tok = step_cost(tok, QWEN25_7B_1M, A5000_X4, 2, "bf16") - step_cost(tok, QWEN25_7B_1M, A5000_X4, 1, "bf16")
    split_pag = step_cost(pag, QWEN25_7B_1M, A5000_X4, 2, "bf16") - step_cost(pag, QWEN25_7B_1M, A5000_X4, 1, "bf16")
    assert split_pag < split_tok
    assert step_cost(tok, QWEN25_7B_1M, A5000_X4, 1, "bf16") == step_cost(pag, QWEN25_7B_1M, A5000_X4, 1, "bf16")
