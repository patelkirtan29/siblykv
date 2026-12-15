"""Run a grid of eval_sparse_decode.py configurations in one process (model loaded once).

  python scripts/run_sparse_eval.py configs/sparse_eval/<grid>.json
Grid file: {"base": {flag: value, ...}, "runs": [{flag: value, ...}, ...]}; flags are eval_sparse_decode.py's
long options without the leading dashes (underscores or dashes both fine). A failed run is logged and
the grid continues; the exit code is 1 if any run failed.
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("eval_sparse_decode", pathlib.Path(__file__).with_name("eval_sparse_decode.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def argv_of(cfg):
    out = []
    for k, v in cfg.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            out.append(flag)
        elif isinstance(v, list):
            out += [flag, *map(str, v)]
        else:
            out += [flag, str(v)]
    return out


def main(path):
    grid = json.loads(pathlib.Path(path).read_text())
    models, failed = {}, 0
    for i, run in enumerate(grid["runs"]):
        cfg = {**grid["base"], **run}
        print(f"=== run {i + 1}/{len(grid['runs'])}: {cfg}", flush=True)
        try:
            ev.main(argv_of(cfg), models=models)
        except Exception as e:  # keep going; the failure is in the log
            failed += 1
            print(f"FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"done: {len(grid['runs']) - failed} ok, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1])
