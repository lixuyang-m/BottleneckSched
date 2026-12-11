"""Export high-level schedules for continuous execution.

Every method is evaluated exactly as in scripts/evaluate.py (contention ON);
in addition, every committed dispatch (route, timing) and the task timing are
stored.  Default: the 20 lowest-seed instances of the (50, 15, 5) test setting.

    python continuous/export_schedules.py --set data/instances/test.json --setting 50_5x3 \
        --checkpoints ours=checkpoints/ours_seed0.pt attention_rl=checkpoints/attention_rl_seed0.pt \
        --methods ours attention_rl greedy avnr

AVNR is a wall-clock-limited search, so its re-run schedules differ slightly
from run to run; the schedules used in the paper are in results/continuous/schedules.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AVNR_TIME = 5.0
INSTANCE_KEYS = ("topology_spec", "n_tasks", "n_species", "agents_per_species", "species_capabilities",
                 "depot_topo_nodes", "task_types", "task_topo_nodes", "task_exec_times",
                 "task_requirements", "max_time", "seed")


def extract_schedule(scen, idx: int) -> dict:
    nt = int(scen.n_tasks[idx].item())
    na = int(scen.n_agents[idx].item())
    task_members, member_arrival = {}, {}
    for t in range(nt):
        members = scen.task_members[idx, t, :na].nonzero(as_tuple=True)[0].tolist()
        task_members[str(t)] = [int(a) for a in members]
        member_arrival[str(t)] = {str(a): float(scen.task_member_arrival[idx, t, a].item()) for a in members}
    task_finish = [float(v) for v in scen.task_time_finish[idx, :nt].tolist()]
    finished = [bool(v) for v in scen.task_finished[idx, :nt].tolist()]
    agent_species = [int(scen.agent_species_id[idx, a].item()) for a in range(na)]
    done_times = [task_finish[t] for t in range(nt) if finished[t]]
    return {"schedule": {
        "events": [dict(e) for e in scen.dispatch_log[idx]],
        "task_members": task_members,
        "member_arrival": member_arrival,
        "task_start": [float(v) for v in scen.task_time_start[idx, :nt].tolist()],
        "task_finish": task_finish,
        "task_finished": finished,
        "last_task_finish": max(done_times) if done_times else None,
        "bottleneck_edges": sorted(sorted([int(a), int(b)]) for a, b in scen.gate_simulators[idx].bottleneck_edges),
        "agent_species": agent_species,
        "agent_depot_node": [int(scen.depot_topo_node[idx, s].item()) for s in agent_species],
    }}


def _baseline_job(job):
    method, inst, avnr_time = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from bsched.evaluate import run_assignment
    random.seed(inst["seed"])
    np.random.seed(inst["seed"] % (2 ** 32))
    if method == "greedy":
        from bsched.baselines.greedy import greedy_solve_with_metrics
        assignment = greedy_solve_with_metrics(inst)["assignment"]
    else:
        from bsched.baselines.avnr import avnr_solve
        assignment = avnr_solve(inst, time_limit=avnr_time)
    row = run_assignment(assignment, inst, strict=method != "greedy", extract=extract_schedule)
    row["schedule"]["assignment"] = {str(a): list(r) for a, r in assignment.items()}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=str(ROOT / "data/instances/test.json"))
    ap.add_argument("--setting", default="50_5x3")
    ap.add_argument("--n-instances", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=["ours", "attention_rl", "greedy", "avnr"],
                    choices=["ours", "attention_rl", "greedy", "avnr"])
    ap.add_argument("--checkpoints", nargs="*", default=[
        f"ours={ROOT / 'checkpoints/ours_seed0.pt'}",
        f"attention_rl={ROOT / 'checkpoints/attention_rl_seed0.pt'}"], help="method=path")
    ap.add_argument("--avnr-time", type=float, default=AVNR_TIME)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/continuous/schedules")
    args = ap.parse_args()

    from bsched.evaluate import evaluate_policy

    ckpts = dict(c.split("=", 1) for c in args.checkpoints)
    insts = [i for i in json.loads(Path(args.set).read_text())["instances"] if i["setting"] == args.setting]
    insts = sorted(insts, key=lambda i: i["seed"])[: args.n_instances]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        t0 = time.perf_counter()
        if method in ("ours", "attention_rl"):
            rows = evaluate_policy(ckpts[method], insts, extract=extract_schedule)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_baseline_job, [(method, i, args.avnr_time) for i in insts], chunksize=1))
        records = []
        for inst, row in zip(insts, rows):
            sched = row.pop("schedule")
            sched["metrics"] = row
            records.append({"instance": {k: inst[k] for k in INSTANCE_KEYS}, "schedule": sched})
        ms = [r["schedule"]["metrics"]["makespan"] for r in records]
        sr = [r["schedule"]["metrics"]["success_rate"] for r in records]
        payload = {"method": method, "setting": args.setting,
                   "avnr_time": args.avnr_time if method == "avnr" else None,
                   "summary": {"makespan_mean": float(np.mean(ms)), "tcr": 100.0 * float(np.mean(sr)),
                               "sr": 100.0 * float(np.mean([v >= 1 - 1e-9 for v in sr]))},
                   "instances": records}
        out = args.out_dir / f"{args.setting}_{method}.json"
        out.write_text(json.dumps(payload, indent=1, allow_nan=False))
        print(f"[{method}] {payload['summary']} ({time.perf_counter() - t0:.1f}s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
