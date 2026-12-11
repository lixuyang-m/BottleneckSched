"""Summarise continuous-execution episodes (table of the continuous-execution experiment).

    python continuous/aggregate.py [--episodes outputs/continuous/episodes]

Per method: TCR and SR in continuous execution; MS = time of the last completed
task in high-level time units (averaged over all instances); MS/MS^H = ratio of
the continuous to the high-level makespan; Head-on = number of head-on
encounters inside passages.  Also prints the paired comparison of Ours with
Attention-RL and Greedy (Wilcoxon signed-rank test on the continuous makespans).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
ROWS = [("AVNR", "avnr", "on"), ("Greedy", "greedy", "on"), ("Attention-RL", "attention_rl", "on"),
        ("Ours w/o adapter", "ours", "off"), ("Ours", "ours", "on")]


def load(root: Path, setting: str, method: str, adapter: str) -> dict:
    d = root / f"{setting}_{method}_adapter{adapter}"
    return {int(json.loads(f.read_text())["seed"]): json.loads(f.read_text()) for f in sorted(d.glob("seed*.json"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=ROOT / "outputs" / "continuous" / "episodes")
    ap.add_argument("--setting", default="50_5x3")
    args = ap.parse_args()

    data = {}
    print(f"{'Method':<18}{'n':>4}{'TCR':>8}{'SR':>8}{'MS':>8}{'MS/MS^H':>10}{'Head-on':>9}{'R-R contacts':>14}")
    for label, method, adapter in ROWS:
        rs = load(args.episodes, args.setting, method, adapter)
        if not rs:
            continue
        data[label] = rs
        v = list(rs.values())
        print(f"{label:<18}{len(v):>4}{100 * np.mean([r['tcr'] for r in v]):>8.1f}"
              f"{100 * np.mean([r['success'] for r in v]):>8.1f}"
              f"{np.mean([r['makespan_units'] for r in v if r['makespan_units'] is not None]):>8.1f}"
              f"{np.mean([r['makespan_ratio'] for r in v if r['makespan_ratio'] is not None]):>10.3f}"
              f"{sum(r['headon_encounters'] for r in v):>9d}"
              f"{sum(r['safety']['robot_robot_contacts'] for r in v):>14d}")
    if "Ours" in data:
        ours = data["Ours"]
        for other in ("Attention-RL", "Greedy"):
            if other not in data:
                continue
            seeds = sorted(s for s in ours if s in data[other] and ours[s]["success"] and data[other][s]["success"])
            a = np.array([ours[s]["makespan_units"] for s in seeds])
            b = np.array([data[other][s]["makespan_units"] for s in seeds])
            print(f"Ours vs {other}: lower MS on {int((a < b).sum())}/{len(seeds)} instances, "
                  f"Wilcoxon p = {wilcoxon(a, b).pvalue:.2g}")


if __name__ == "__main__":
    main()
