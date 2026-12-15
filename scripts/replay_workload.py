"""Replay a mixed workload of sibling groups on a fixed GPU pool and score placement policies.

  python scripts/replay_workload.py --cost results/crossover/cost_h100.json \\
      --measured results/crossover/h100_w1.csv,results/crossover/h100_w2.csv,results/crossover/h100_w4.csv \\
      --workload "131072:32:low,262144:8:high,65536:16:mid" --pool 4 --lam 0,0.5,inf --tpot 30 \\
      --gpu-mem-gib 80 --out results/scheduler/replay_h100.json

  python scripts/replay_workload.py --cost synthetic --synthetic 12 --seed 0 --gpu-mem-gib 23.57

Workload items are prefix_len:siblings:overlap[:steps]; overlap is low|mid|high or a numeric union factor
(union pages / one sibling's selected pages, 1..siblings). Groups arrive in the listed order (--synthetic
draws a random mix and arrival order). Each group decodes `steps` tokens; its union grows by
--union-growth pages per step and placements are re-checked every 256 steps (ours/oracle), moving only when
the predicted saving over the remaining steps exceeds --move-ms. Queued groups start when GPUs free up.

Policies: ours, always_one, always_split, length_rule, oracle (ours deciding on measured rows). Decisions use
the cost model; step times are scored on the measured rows when --measured is given (falling back to the
model for unmeasured cells, counted in truth_fallbacks), else on the cost model itself. Per lam and policy:
mean/p95 step ms, GPU-seconds, comm ms, groups not fitting / queued, makespan, moves, oracle regret.
--cost synthetic uses a built-in analytic stand-in (SyntheticCost) for dry runs before task B's fit exists.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sibylkv.placement import (DOES_NOT_FIT, PAGE, POLICIES, PRECISION_ORDER, QUEUED,  # noqa: E402
                               RECHECK_INTERVAL, TOPK_RATIO, Group, MeasuredCost, PrecisionAliases, fits_computed,
                               fits_from_measured, place, recheck, union_at)

OVERLAP_UNION = {"high": 0.1, "mid": 0.4, "low": 0.8}   # union factor = 1 + frac * (siblings - 1)
DEFAULT_STEPS = 1024
LENGTHS = (65536, 131072, 262144)
SIBLINGS = (4, 8, 16, 32)


class SyntheticCost:
    """Analytic stand-in with the task-B shape: selection scan s1*L/d, union-aware attention a1*union/d,
    and for d > 1 communication c0 + c1*log2(d) + c2*n. Quantized precisions read fewer bytes. Not measured."""

    def __init__(self, s0=1.0, s1=2.0e-5, a0=1.5, a1=6.0e-3, c0=0.8, c1=0.4, c2=0.03):
        self.s0, self.s1, self.a0, self.a1, self.c0, self.c1, self.c2 = s0, s1, a0, a1, c0, c1, c2

    def comm_ms(self, prefix_len, siblings, union_pages, precision, d):
        return 0.0 if d == 1 else self.c0 + self.c1 * math.log2(d) + self.c2 * siblings

    def predict_ms(self, prefix_len, siblings, union_pages, precision, d):
        bytes_scale = {"bf16": 1.0, "fp8": 0.6, "int4_kc": 0.45}[precision] + (0.1 if precision != "bf16" else 0)
        return (self.s0 + self.s1 * prefix_len / d + self.a0 + self.a1 * union_pages * bytes_scale / d
                + self.comm_ms(prefix_len, siblings, union_pages, precision, d))


def budget_pages(prefix_len):
    return max(1, int(prefix_len // PAGE * TOPK_RATIO))


def make_group(name, prefix_len, siblings, overlap, accuracy_ok=None):
    if overlap in OVERLAP_UNION:
        uf = 1 + OVERLAP_UNION[overlap] * (siblings - 1)
    else:
        uf = float(overlap)
        if not 1 <= uf <= siblings:
            raise ValueError(f"union factor {uf} outside [1, {siblings}]")
    return Group(name, prefix_len, siblings, round(budget_pages(prefix_len) * uf), accuracy_ok)


def parse_workload(s: str, accuracy_ok=None):
    out = []
    for i, item in enumerate(x.strip() for x in s.split(",")):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"workload item {item!r}: expected prefix_len:siblings:overlap[:steps]")
        L, n = int(parts[0]), int(parts[1])
        steps = int(parts[3]) if len(parts) == 4 else DEFAULT_STEPS
        out.append((make_group(f"g{i}:{L}x{n}:{parts[2]}", L, n, parts[2], accuracy_ok), steps))
    return out


def synthetic_workload(count: int, seed: int = 0, accuracy_ok=None):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        L, n, ov = rng.choice(LENGTHS), rng.choice(SIBLINGS), rng.choice(tuple(OVERLAP_UNION))
        out.append((make_group(f"g{i}:{L}x{n}:{ov}", L, n, ov, accuracy_ok), rng.choice((512, 1024, 2048))))
    rng.shuffle(out)
    return out


class Truth:
    """Step times used for scoring: measured rows where present, else the model."""

    def __init__(self, model, measured: MeasuredCost | None):
        self.model, self.measured, self.fallbacks = model, measured, 0

    def _src(self, *args):
        if self.measured is not None:
            try:
                return self.measured.predict_ms(*args), self.measured
            except KeyError:
                self.fallbacks += 1
        return self.model.predict_ms(*args), self.model

    def step(self, *args):
        ms, src = self._src(*args)
        comm = src.comm_ms(*args) if hasattr(src, "comm_ms") else None
        return ms, comm


def _p95(samples):
    """Weighted 95th percentile of (value, weight)."""
    if not samples:
        return None
    samples = sorted(samples)
    total = sum(w for _, w in samples)
    acc = 0
    for v, w in samples:
        acc += w
        if acc >= 0.95 * total:
            return v
    return samples[-1][0]


def simulate(policy, workload, pool, cost, truth: Truth, fits, lam, tpot, union_growth, move_ms, measured):
    steps_of = {g.name: s for g, s in workload}
    pending = [g for g, _ in workload]
    free = pool
    running = {}       # name -> dict(a=Assignment, done=steps done)
    events = []        # (time_ms, seq, name)
    seq = 0
    samples, gpu_ms, comm_total, comm_known, moves = [], 0.0, 0.0, True, 0
    not_fitting, queued_names, waits = [], set(), {}
    in_use_max = 0
    recheck_policy = policy in ("ours", "oracle")
    rcost = cost if policy != "oracle" else (measured if measured is not None else cost)

    def start(now):
        nonlocal free, pending, seq, in_use_max
        if not pending:
            return
        out = place(pending, pool, cost, fits, lam=lam, tpot_ms=tpot, policy=policy,
                    measured=measured if measured is not None else cost, free_gpus=free)
        still = []
        for a in out:
            if a.status == DOES_NOT_FIT:
                not_fitting.append(a.group.name)
            elif a.status == QUEUED:
                still.append(a.group)
                queued_names.add(a.group.name)
            else:
                free -= a.d
                waits[a.group.name] = now
                running[a.group.name] = {"a": a, "done": 0, "g0": a.group}
                schedule(a.group.name, now)
        pending = still
        in_use_max = max(in_use_max, pool - free)

    def schedule(name, now):
        nonlocal seq, gpu_ms, comm_total, comm_known
        r = running[name]
        a, done = r["a"], r["done"]
        chunk = min(RECHECK_INTERVAL, steps_of[name] - done)
        u = union_at(r["g0"], done, union_growth)
        ms, comm = truth.step(a.group.prefix_len, a.group.siblings, u, a.precision, a.d)
        samples.append((ms, chunk))
        gpu_ms += a.d * ms * chunk
        if a.d == 1:
            comm = 0.0                      # no communication on one GPU, whatever the source
        if comm is None:
            comm_known = False
        else:
            comm_total += comm * chunk
        r["done"] = done + chunk
        seq += 1
        heapq.heappush(events, (now + ms * chunk, seq, name))

    now = 0.0
    start(now)
    while events:
        now, _, name = heapq.heappop(events)
        r = running[name]
        if r["done"] >= steps_of[name]:
            free += r["a"].d
            del running[name]
            start(now)
            continue
        at = now
        if recheck_policy:
            a = r["a"]
            u = union_at(r["g0"], r["done"], union_growth)
            b = recheck(a, u, steps_of[name] - r["done"], rcost, fits, lam=lam, tpot_ms=tpot,
                        free_gpus=free, move_ms=move_ms)
            if b.moved:
                moves += 1
                free += a.d - b.d
                at = now + move_ms
                in_use_max = max(in_use_max, pool - free)
            r["a"] = b
        schedule(name, at)

    n_samples = sum(w for _, w in samples)
    mean = sum(v * w for v, w in samples) / n_samples if n_samples else None
    return {
        "mean_step_ms": mean,
        "p95_step_ms": _p95(samples),
        "gpu_seconds": gpu_ms / 1000.0,
        "comm_ms": comm_total,
        "comm_ms_complete": comm_known,     # False: some d>1 steps were scored on a model without a comm split
        "groups_not_fitting": len(not_fitting),
        "not_fitting": not_fitting,
        "groups_queued": len(queued_names),
        "mean_wait_s": (sum(waits.values()) / len(waits) / 1000.0) if waits else None,
        "makespan_s": now / 1000.0,
        "moves": moves,
        "decode_steps": n_samples,
        "max_gpus_in_use": in_use_max,
    }


def _regret(r, o, key):
    if r[key] is None or o[key] in (None, 0):
        return None
    return (r[key] - o[key]) / o[key]


def run(workload, pool, cost, measured, fits, lams, tpot, union_growth, move_ms, policies=POLICIES):
    results = {}
    fallbacks = {}
    for lam_key in lams:
        lam = math.inf if lam_key in ("inf", "infinity") else float(lam_key)
        per = {}
        for pol in policies:
            truth = Truth(cost, measured)
            per[pol] = simulate(pol, workload, pool, cost, truth, fits, lam, tpot, union_growth, move_ms, measured)
            fallbacks[pol] = truth.fallbacks
        o = per.get("oracle")
        for pol, r in per.items():
            r["truth_fallbacks"] = fallbacks[pol]
            r["oracle_regret"] = _regret(r, o, "mean_step_ms") if o else None
            r["oracle_regret_gpu_seconds"] = _regret(r, o, "gpu_seconds") if o else None
            r["oracle_regret_makespan"] = _regret(r, o, "makespan_s") if o else None
            if r["groups_not_fitting"] != (o or r)["groups_not_fitting"]:
                r["oracle_regret_note"] = "different groups ran; regret compares unlike workloads"
        results[lam_key] = per
    return results


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cost", required=True, help="CostModel JSON (sibylkv.cost_model) or 'synthetic'")
    ap.add_argument("--measured", default=None, help="comma-separated crossover CSVs (oracle + scoring)")
    ap.add_argument("--method", default=None, help="only measured rows with this method (default: the cost "
                    "model's fit filters)")
    ap.add_argument("--workload", default=None, help="prefix_len:siblings:overlap[:steps],...")
    ap.add_argument("--synthetic", type=int, default=0, help="draw N random groups instead of --workload")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--lam", default="0,0.5,inf", help="comma-separated lambdas (inf allowed)")
    ap.add_argument("--tpot", type=float, default=None, help="time-per-token target, ms per decode step")
    ap.add_argument("--fit", default=None, help="measured fit rows (results/scheduler/fit_<gpu>.jsonl)")
    ap.add_argument("--gpu-mem-gib", type=float, default=80.0, help="computed fit bound when --fit is absent")
    ap.add_argument("--reserve-gib", type=float, default=None)
    ap.add_argument("--accuracy-ok", default=",".join(PRECISION_ORDER), help="precisions allowed on 1 GPU")
    ap.add_argument("--union-growth", type=float, default=0.0, help="union pages added per decode step")
    ap.add_argument("--move-ms", type=float, default=200.0, help="cost of moving a group's KV")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def load_cost(spec):
    if spec == "synthetic":
        return SyntheticCost()
    from sibylkv.cost_model import CostModel  # task B; imported lazily
    return PrecisionAliases(CostModel.from_json(spec))


def main(argv=None):
    a = parse_args(argv)
    allowed = {p.strip() for p in a.accuracy_ok.split(",") if p.strip()}
    acc = {p: p in allowed for p in PRECISION_ORDER}
    if a.synthetic:
        workload = synthetic_workload(a.synthetic, a.seed, acc)
    elif a.workload:
        workload = parse_workload(a.workload, acc)
    else:
        raise SystemExit("give --workload or --synthetic N")
    cost = load_cost(a.cost)
    measured = None
    if a.measured:
        # score/oracle on the same rows the cost model was fitted on: its recorded filters, unless overridden
        filt = dict((getattr(cost, "meta", None) or {}).get("filters") or {})
        method = a.method or filt.pop("method", None)
        gpu = filt.pop("gpu", None)
        filt = {k: (int(v) if k == "page" and v not in (None, "") else v) for k, v in filt.items()}
        measured = MeasuredCost(a.measured.split(","), method=method, gpu=gpu, filters=filt)
    if a.fit:
        fits = fits_from_measured(a.fit)
    else:
        kw = {} if a.reserve_gib is None else {"reserve_gib": a.reserve_gib}
        fits = fits_computed(a.gpu_mem_gib, **kw)
    lams = [x.strip() for x in a.lam.split(",") if x.strip()]
    results = run(workload, a.pool, cost, measured, fits, lams, a.tpot, a.union_growth, a.move_ms)
    res = {
        "config": {"cost": a.cost, "measured": a.measured, "pool": a.pool, "lam": lams, "tpot_ms": a.tpot,
                   "fit": a.fit or f"computed {a.gpu_mem_gib} GiB", "accuracy_ok": sorted(allowed),
                   "union_growth": a.union_growth, "move_ms": a.move_ms,
                   "scored_on": "measured rows (model fallback)" if measured else "cost model",
                   "oracle_source": "measured rows" if measured else "cost model (same as ours)"},
        "workload": [{"name": g.name, "prefix_len": g.prefix_len, "siblings": g.siblings,
                      "union_pages": g.union_pages, "steps": s} for g, s in workload],
        "results": results,
    }
    for lam_key, per in results.items():
        print(f"lam={lam_key}")
        print(f"  {'policy':<13}{'mean ms':>9}{'p95 ms':>9}{'GPU-s':>9}{'comm ms':>10}{'nofit':>6}{'queued':>7}"
              f"{'moves':>6}{'span s':>8}{'regret':>8}")
        for pol, r in per.items():
            f = lambda x, s: "-".rjust(int(s.split(".")[0])) if x is None else format(x, s)  # noqa: E731
            print(f"  {pol:<13}{f(r['mean_step_ms'], '9.2f')}{f(r['p95_step_ms'], '9.2f')}"
                  f"{f(r['gpu_seconds'], '9.2f')}{f(r['comm_ms'], '10.1f')}{r['groups_not_fitting']:>6}"
                  f"{r['groups_queued']:>7}{r['moves']:>6}{f(r['makespan_s'], '8.2f')}"
                  f"{f(r['oracle_regret'], '8.3f')}")
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
