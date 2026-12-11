"""Single-instance computation time (CT) of a learned scheduler.

Each instance is rolled out alone (batch size 1) on one CPU thread.  CT is the
time spent in feature construction (environment observation) and policy
inference; the simulation of the execution is excluded.  The makespan and
completion of every instance are recorded as well and equal the batched
evaluation of scripts/evaluate.py.

    python scripts/time_policy.py --set data/instances/test.json \
        --checkpoint checkpoints/ours_seed0.pt --out results/timing/ours_seed0_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from bsched.checkpoint import build_experiment, close_experiment
    from bsched.evaluate import RL_MAX_STEPS, episode_metrics, scenario_of, size_patches

    insts = json.loads(Path(args.set).read_text())["instances"]
    groups = {}
    for inst in insts:
        groups.setdefault(inst["setting"], []).append(inst)
    rows = []
    for setting, group in groups.items():
        env_patch, model_patch, step_scale = size_patches(group)
        max_steps = int(RL_MAX_STEPS * step_scale)
        exp = build_experiment(args.checkpoint, n_envs=1, max_steps=max_steps, model_patch=model_patch,
                               env_patch={"makespan_ref": "tmax", "gate_mix": False, "enable_gate_queue": True,
                                          **env_patch})
        try:
            scen = scenario_of(exp.test_env)
            obs_t = [0.0]
            observation = scen.observation

            def timed_observation(*a, **k):
                t0 = time.perf_counter()
                out = observation(*a, **k)
                obs_t[0] += time.perf_counter() - t0
                return out

            scen.observation = timed_observation
            for inst in group:
                scen.eval_mode, scen.eval_instances, scen.eval_cursor = True, [inst], 0
                with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
                    obs_t[0] = 0.0
                    td = exp.test_env.reset()
                    policy_s, latency, steps = 0.0, [], 0
                    for _ in range(max_steps):
                        if bool(scen.episode_done.all().item()):
                            break
                        t0 = time.perf_counter()
                        td = exp.policy(td)
                        dt = time.perf_counter() - t0
                        o0 = obs_t[0]
                        td = exp.test_env.step(td)["next"]
                        policy_s += dt
                        latency.append(dt + obs_t[0] - o0)
                        steps += 1
                rows.append({"setting": setting, "seed": inst["seed"], **episode_metrics(scen, 0), "steps": steps,
                             "policy_s": policy_s, "obs_s": obs_t[0], "ct_s": policy_s + obs_t[0],
                             "lat_mean_s": float(np.mean(latency)) if latency else 0.0,
                             "lat_p95_s": float(np.percentile(latency, 95)) if latency else 0.0})
            print(f"{setting}: {len(group)} instances, mean CT "
                  f"{np.mean([r['ct_s'] for r in rows if r['setting'] == setting]):.3f} s", flush=True)
        finally:
            close_experiment(exp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": Path(args.set).name, "checkpoint": Path(args.checkpoint).name,
                               "rows": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
