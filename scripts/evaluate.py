"""Evaluate schedulers on an instance set (shared-passage contention ON).

    # learned policies: one result file, keyed by checkpoint name
    python scripts/evaluate.py rl --set data/instances/test.json \
        --checkpoints checkpoints/*.pt --out results/rl_test.json
    # baselines: plan, then execute the plan in the environment
    python scripts/evaluate.py baselines --set data/instances/test.json \
        --methods Greedy AVNR CTAS-D --avnr-time 5 --ctas-time 30 --out results/baselines_test.json

Rows: {setting, seed, makespan, success_rate[, solve_time, solver_status]}.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _load_set(path):
    return json.loads(Path(path).read_text())["instances"]


def _row(inst, res):
    return {"setting": inst["setting"], "seed": inst["seed"],
            "makespan": float(res["makespan"]), "success_rate": float(res["success_rate"])}


def _solve_and_replay(job):
    method, inst, avnr_time, ctas_time, ctas_threads = job
    from bsched.evaluate import run_assignment
    random.seed(inst["seed"])
    np.random.seed(inst["seed"] % (2 ** 32))
    status = None
    t0 = time.perf_counter()
    if method == "Greedy":
        from bsched.baselines.greedy import greedy_solve_with_metrics
        assignment = greedy_solve_with_metrics(inst)["assignment"]
    elif method == "AVNR":
        from bsched.baselines.avnr import avnr_solve
        assignment = avnr_solve(inst, time_limit=avnr_time)
    elif method == "CTAS-D":
        from bsched.baselines.ctas_d import LAST_CTAS_D_STATUS, ctas_d_solve
        assignment = ctas_d_solve(inst, time_limit=ctas_time, num_workers=ctas_threads)
        status = str(LAST_CTAS_D_STATUS.get("status"))
    else:
        raise ValueError(method)
    solve_time = time.perf_counter() - t0
    # Greedy keeps taking the nearest open task online once its list is done;
    # the offline plans are executed strictly.
    res = run_assignment(assignment, inst, strict=method != "Greedy")
    return method, dict(_row(inst, res), solve_time=solve_time, solver_status=status)


def cmd_baselines(args):
    insts = _load_set(args.set)
    jobs = [(m, inst, args.avnr_time, args.ctas_time, args.ctas_threads) for m in args.methods for inst in insts]
    results = {m: [] for m in args.methods}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (method, row) in enumerate(pool.map(_solve_and_replay, jobs, chunksize=1)):
            results[method].append(row)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} done", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": Path(args.set).name, "results": results,
                               "settings": {"avnr_time": args.avnr_time, "ctas_time": args.ctas_time,
                                            "ctas_threads": args.ctas_threads}}, indent=1))
    print(f"wrote {out}")


def _eval_checkpoint(job):
    ckpt, insts = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from bsched.evaluate import evaluate_policy
    return ckpt, [_row(i, r) for i, r in zip(insts, evaluate_policy(ckpt, insts))]


def cmd_rl(args):
    insts = _load_set(args.set)
    by_setting = defaultdict(list)
    for inst in insts:
        by_setting[inst["setting"]].append(inst)
    jobs = [(str(c), group) for c in args.checkpoints for group in by_setting.values()]
    results = {Path(c).stem: [] for c in args.checkpoints}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ckpt, rows in pool.map(_eval_checkpoint, jobs, chunksize=1):
            results[Path(ckpt).stem].extend(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": Path(args.set).name, "results": results}, indent=1))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baselines")
    b.add_argument("--set", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--methods", nargs="+", default=["Greedy", "AVNR", "CTAS-D"],
                   choices=["Greedy", "AVNR", "CTAS-D"])
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--avnr-time", type=float, default=5.0)
    b.add_argument("--ctas-time", type=float, default=30.0)
    b.add_argument("--ctas-threads", type=int, default=16)
    r = sub.add_parser("rl")
    r.add_argument("--set", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--checkpoints", nargs="+", required=True)
    r.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"baselines": cmd_baselines, "rl": cmd_rl}[args.cmd](args)


if __name__ == "__main__":
    main()
