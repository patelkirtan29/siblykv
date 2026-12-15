"""CPU tests for scripts/build_accuracy_grid.py: eval_sparse_decode result JSONs -> accuracy_grid_<gpu>.json."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("build_accuracy_grid")

SKIP = [0, 1, 27]
CKPT = "~/sibylkv-ckpt/indexer_Qwen2.5-7B-Instruct-1M_long.pt"


def _setting(mode, k, b, **metrics):
    return {"mode": mode, "topk_ratio": k, "block_size": b, **metrics}


def _write(d, name, task, seed, prefix, precision=None, skip=None, selector="indexer", ckpt=CKPT, acc=None,
           top1=None, kl=None, extra_args=None, other_acc=0.0):
    """One eval_sparse_decode JSON. precision None -> an older JSON without kv_precision (= bf16)."""
    args = {"task": task, "model": "Qwen/Qwen2.5-7B-Instruct-1M", "prefix_tokens": prefix, "seed": seed,
            "selector": selector, "indexer_ckpt": ckpt}
    if precision is not None:
        args["kv_precision"] = precision
    if skip is not None:
        args["kv_skip_layers"] = skip
    args.update(extra_args or {})
    if task == "needle":
        m, other = {"accuracy": acc}, {"accuracy": other_acc}
    else:
        m, other = {"top1_agreement": top1, "kl_mean": kl}, {"top1_agreement": 0.0, "kl_mean": 9.0}
    settings = {"dense": _setting("dense", None, None, **other),
                "topk_blk@k0.03125_b64": _setting("topk_blk", 0.03125, 64, **m),
                "union_blk@k0.03125_b64": _setting("union_blk", 0.03125, 64, **other),
                "topk_blk@k0.015625_b64": _setting("topk_blk", 0.015625, 64, **other)}
    p = pathlib.Path(d) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"prefix_len": prefix - 100, "settings": settings, "args": args}))
    return p


def _build(tmp_path, *extra):
    out = tmp_path / "grid.json"
    G.main(["--inputs", str(tmp_path / "runs"), "--selector", "indexer", "--skip-layers", "0", "1", "27",
            "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_needle_averaged_over_seeds_and_drop_vs_bf16(tmp_path):
    r = tmp_path / "runs"
    _write(r, "a.json", "needle", 0, 65536, acc=1.0)                       # old JSON: no kv_precision = bf16
    _write(r, "b.json", "needle", 1, 65536, precision="bf16", skip=[], acc=0.9375)
    _write(r, "c.json", "needle", 0, 65536, precision="fp8", skip=SKIP, acc=0.9375)
    _write(r, "d.json", "needle", 1, 65536, precision="fp8", skip=SKIP, acc=0.875)
    g = _build(tmp_path)
    cell = g["65536"]
    assert cell["bf16"]["needle"] == pytest.approx(0.96875) and cell["bf16"]["seeds"] == 2
    assert cell["bf16"]["needle_drop"] == 0.0
    assert cell["fp8"]["needle"] == pytest.approx(0.90625) and cell["fp8"]["seeds"] == 2
    assert cell["fp8"]["needle_drop"] == pytest.approx(6.25)
    assert cell["fp8"]["top1"] is None and cell["fp8"]["kl"] is None       # no fidelity runs


def test_drop_uses_seeds_shared_with_bf16(tmp_path):
    r = tmp_path / "runs"
    for s, a in enumerate([1.0, 1.0, 0.5]):
        _write(r, f"b{s}.json", "needle", s, 65536, acc=a)
    _write(r, "f0.json", "needle", 0, 65536, precision="fp8", skip=SKIP, acc=1.0)
    _write(r, "f1.json", "needle", 1, 65536, precision="fp8", skip=SKIP, acc=0.75)
    cell = _build(tmp_path)["65536"]
    assert cell["bf16"]["needle"] == pytest.approx(2.5 / 3)                # all seeds
    assert cell["fp8"]["needle"] == pytest.approx(0.875)
    assert cell["fp8"]["drop_seeds"] == [0, 1]
    assert cell["fp8"]["needle_drop"] == pytest.approx(12.5)               # paired on seeds 0,1: 1.0 - 0.875


def test_fidelity_top1_kl_and_no_bf16_gives_null_drop(tmp_path):
    r = tmp_path / "runs"
    _write(r, "n.json", "needle", 0, 131072, precision="int4_kc", skip=SKIP, acc=0.9375)
    _write(r, "f0.json", "fidelity", 0, 131072, precision="int4_kc", skip=SKIP, top1=0.95, kl=0.01)
    _write(r, "f1.json", "fidelity", 1, 131072, precision="int4_kc", skip=SKIP, top1=0.93, kl=0.03)
    cell = _build(tmp_path)["131072"]["int4_kc"]
    assert cell["needle_drop"] is None
    assert cell["top1"] == pytest.approx(0.94) and cell["kl"] == pytest.approx(0.02)
    assert cell["fidelity_seeds"] == 2


def test_filters_skip_layers_selector_and_kv_fields(tmp_path):
    r = tmp_path / "runs"
    _write(r, "bf.json", "needle", 0, 65536, acc=1.0)
    _write(r, "fp8_skip.json", "needle", 0, 65536, precision="fp8", skip=SKIP, acc=0.9375)
    _write(r, "fp8_noskip.json", "needle", 0, 65536, precision="fp8", skip=[], acc=0.0)     # filtered
    _write(r, "fp8_old.json", "needle", 0, 65536, precision="fp8", acc=0.0)                 # no skip field
    _write(r, "oracle.json", "needle", 0, 65536, precision="fp8", skip=SKIP, selector="oracle", acc=0.0)
    _write(r, "real.json", "needle", 0, 65536, precision="fp8", skip=SKIP, acc=0.5,
           extra_args={"kv_store": "real", "kv_prefill": "quant"})
    cell = _build(tmp_path)["65536"]
    assert cell["fp8"]["needle"] == pytest.approx((0.9375 + 0.5) / 2)    # kv_store/prefill unfiltered by default
    cell = _build(tmp_path, "--kv-store", "fake")["65536"]
    assert cell["fp8"]["needle"] == pytest.approx(0.9375)                 # absent kv_store = fake
    cell = _build(tmp_path, "--kv-prefill", "quant")["65536"]
    assert cell["fp8"]["needle"] == pytest.approx(0.5)                    # absent kv_prefill = bf16
    assert cell["bf16"]["needle"] == 1.0          # bf16 is the baseline whatever the quant-only filters say


def test_mode_k_page_select_the_setting(tmp_path):
    r = tmp_path / "runs"
    _write(r, "bf.json", "needle", 0, 65536, acc=1.0, other_acc=0.25)
    assert _build(tmp_path)["65536"]["bf16"]["needle"] == 1.0
    assert _build(tmp_path, "--mode", "union_blk")["65536"]["bf16"]["needle"] == 0.25
    assert _build(tmp_path, "--k", "0.015625")["65536"]["bf16"]["needle"] == 0.25


def test_prefix_bucketing_sources_and_reader_compat(tmp_path, capsys):
    r = tmp_path / "runs"
    _write(r, "a.json", "needle", 0, 260000, acc=1.0)
    _write(r, "b.json", "needle", 0, 260000, precision="fp8", skip=SKIP, acc=1.0)
    _write(r, "c.json", "needle", 0, 16384, acc=1.0)                       # outside --lengths: ignored
    g = _build(tmp_path)
    assert set(k for k in g if not k.startswith("_")) == {"262144"}
    assert any(s.endswith("a.json") for s in g["_sources"]["262144"]["bf16"])
    out = capsys.readouterr().out
    assert "missing" in out and "65536" in out and "int4_kc" in out
    assert g["_missing"] and ["65536", "bf16"] in [m[:2] for m in g["_missing"]]
    # scheduler_eval's reader skips the metadata keys
    E = _load("scheduler_eval")
    grid = E.read_grid(str(tmp_path / "grid.json"))
    assert set(grid) == {262144} and grid[262144]["fp8"]["needle_drop"] == 0.0


def test_nominal_prefix():
    assert G.nominal_prefix(65536) == 65536 and G.nominal_prefix(65428) == 65536
    assert G.nominal_prefix(131072) == 131072 and G.nominal_prefix(260000) == 262144
