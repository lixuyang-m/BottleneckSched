"""Print the result tables of the paper from the result files.

    python scripts/summarize.py [--results results]

Main table: TCR (%), SR (%), MS per setting for every scheduler.  Learned
policies: per seed, the mean over the 50 instances of a setting; reported as
mean (and std) over the three seeds.  Baselines: one run, mean over instances.
Ablation: SR / MS of Ours and w/o topo. dist. on the in-distribution settings.
Computation time: mean CT per instance (single CPU thread); Greedy: median
solve time; AVNR / CTAS-D run until their time limits.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SETTINGS = ["30_3x2", "50_5x3", "50_5x5", "75_5x7", "100_5x10"]
LABEL = {"30_3x2": "(30,6,3)", "50_5x3": "(50,15,5)", "50_5x5": "(50,25,5)",
         "75_5x7": "(75,35,5)", "100_5x10": "(100,50,5)"}


def metrics(rows):
    return (100 * np.mean([r["success_rate"] for r in rows]),
            100 * np.mean([r["success_rate"] >= 1 - 1e-9 for r in rows]),
            np.mean([r["makespan"] for r in rows]))


def by_setting(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["setting"]].append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = ap.parse_args()
    R = args.results

    rl, bl = defaultdict(dict), {}
    for split in ("test", "ood"):
        for name, rows in json.loads((R / f"rl_{split}.json").read_text())["results"].items():
            method, seed = name.rsplit("_seed", 1)
            rl[method].setdefault(seed, []).extend(rows)
        for name, rows in json.loads((R / f"baselines_{split}.json").read_text())["results"].items():
            bl.setdefault(name, []).extend(rows)

    table = {}
    for name in ("CTAS-D", "AVNR", "Greedy"):
        bs = by_setting(bl[name])
        table[name] = {s: (metrics(bs[s]), None) for s in SETTINGS if s in bs}
    for method, label in (("attention_rl", "Attention-RL"), ("ours", "Ours"), ("wo_topo_dist", "w/o topo. dist.")):
        per_seed = [by_setting(rows) for rows in rl[method].values()]
        table[label] = {}
        for s in SETTINGS:
            vals = np.array([metrics(ps[s]) for ps in per_seed if s in ps])
            if len(vals):
                table[label][s] = (vals.mean(0), vals.std(0))

    print("Main table (shared-passage contention): TCR % / SR % / MS")
    print(f"{'method':<16}" + "".join(f"{LABEL[s]:>24}" for s in SETTINGS))
    for name in ("CTAS-D", "AVNR", "Greedy", "Attention-RL", "Ours"):
        cells = []
        for s in SETTINGS:
            (tcr, sr, ms), _ = table[name][s]
            cells.append(f"{tcr:6.1f} /{sr:6.1f} /{ms:6.1f}")
        print(f"{name:<16}" + "".join(f"{c:>24}" for c in cells))
    print("std over seeds of the learned policies (max over settings): "
          + ", ".join(f"{n}: SR {max(table[n][s][1][1] for s in SETTINGS):.1f}, "
                      f"MS {max(table[n][s][1][2] for s in SETTINGS):.1f}" for n in ("Attention-RL", "Ours")))

    print("\nAblation (in-distribution): SR % / MS")
    for name in ("Ours", "w/o topo. dist."):
        print(f"{name:<16}" + "".join(f"{table[name][s][0][1]:>10.1f} /{table[name][s][0][2]:6.1f}"
                                      for s in SETTINGS[:3]))

    timing = R / "timing"
    if timing.exists():
        print("\nComputation time per instance (s)")
        ct = {}
        for method, label in (("ours", "Ours"), ("attention_rl", "Attention-RL")):
            vals = defaultdict(list)
            for f in timing.glob(f"{method}_seed*.json"):
                for r in json.loads(f.read_text())["rows"]:
                    vals[r["setting"]].append(r["ct_s"])
            ct[label] = [np.mean(vals[s]) for s in SETTINGS]
        for name in ("Greedy", "AVNR", "CTAS-D"):
            bs = by_setting(bl[name])
            f = np.median if name == "Greedy" else np.mean
            ct[name] = [f([r["solve_time"] for r in bs[s]]) for s in SETTINGS]
        print(f"{'method':<16}" + "".join(f"{LABEL[s]:>12}" for s in SETTINGS))
        for name, v in ct.items():
            print(f"{name:<16}" + "".join(f"{x:>12.3f}" for x in v))


if __name__ == "__main__":
    main()
