"""Generate the test instance sets from the training distribution.

Settings (tasks, species x robots per species), 50 instances each:
    test  30/3x2, 50/5x3, 50/5x5      in the training support
    ood   75/5x7, 100/5x10            beyond it (training: <= 50 tasks, <= 25 robots)
Instance seeds: test 900000 + 1000 * setting_index + i, ood 950000 + 1000 * setting_index + i.
Every instance is checked to load back into the environment unchanged, and
generation is checked to be reproducible.

    python scripts/make_instance_sets.py --out-dir data/instances
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from torchrl.envs.libs.vmas import VmasEnv

from bsched.env import instances as io
from bsched.env.scheduling_env import BottleneckSchedulingEnv

OOD_SEED = 950000
SPLITS = {"test": (io.TEST_SEED, [(30, 3, 2), (50, 5, 3), (50, 5, 5)]),
          "ood": (OOD_SEED, [(75, 5, 7), (100, 5, 10)])}
TRAIN_MAX_TASKS, TRAIN_MAX_AGENTS = 50, 25
GEN_KW = dict(max_time=200.0, topology_templates=("cross",), task_exec_time_range=(1.0, 5.0),
              enable_gate_queue=True, gate_mix=False, makespan_ref="tmax", max_agents=TRAIN_MAX_AGENTS)


def env_factory(nt, ns, per):
    kw = dict(GEN_KW)
    if nt > TRAIN_MAX_TASKS or ns * per > TRAIN_MAX_AGENTS:   # enlarged entity slots
        kw.update(max_tasks=max(nt, TRAIN_MAX_TASKS), max_agents=max(ns * per, TRAIN_MAX_AGENTS))
    return VmasEnv(scenario=BottleneckSchedulingEnv(), num_envs=1, continuous_actions=False, max_steps=2000,
                   device="cpu", tasks_range=(nt, nt), species_range=(ns, ns),
                   agents_per_species_range=(per, per), **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    io.check_reproducible(env_factory, SPLITS["test"][1][0], io.TEST_SEED)
    for split in args.splits:
        base, settings = SPLITS[split]
        out = []
        for k, (nt, ns, per) in enumerate(settings):
            seeds = [base + 1000 * k + i for i in range(args.n)]
            insts = io.generate_instances(env_factory, [(nt, ns, per)] * args.n, seeds)
            env = env_factory(nt, ns, per)
            scen = io._scenario(env)
            for inst in insts:
                inst = json.loads(json.dumps(inst))
                # the JSON copy loads back into the environment as the same instance
                scen.eval_mode, scen.eval_instances, scen.eval_cursor = True, [inst], 0
                env.reset()
                scen.eval_mode = False
                back = json.loads(json.dumps(io.export_instance(scen, 0)))
                diff = [key for key in back if back[key] != inst[key]]
                if diff:
                    raise AssertionError(f"JSON round trip mismatch {diff} (seed {inst['seed']})")
                inst["setting"] = f"{nt}_{ns}x{per}"
                out.append(inst)
            print(f"{split} {nt}_{ns}x{per}: {len(insts)} instances", flush=True)
        path = args.out_dir / f"{split}.json"
        path.write_text(json.dumps({"settings": settings, "instances": out}))
        print(f"wrote {path} ({len(out)} instances)")


if __name__ == "__main__":
    main()
