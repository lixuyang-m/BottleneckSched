"""Result figures of the paper: training curves, per-instance MS, computation time.

    python figures/make_figures.py [--results results] [--out figures]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix",
                     "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"Ours": "#D62728", "Attention-RL": "#1F77B4", "Greedy": "#2CA02C", "AVNR": "#9467BD",
       "CTAS-D": "#8C564B", "w/o topo. dist.": "#000000"}
CW, TW = 3.3, 7.0
SETTINGS = ["30_3x2", "50_5x3", "50_5x5", "75_5x7", "100_5x10"]
LABEL = {"30_3x2": "(30,6,3)", "50_5x3": "(50,15,5)", "50_5x5": "(50,25,5)",
         "75_5x7": "(75,35,5)", "100_5x10": "(100,50,5)"}
ROOT = Path(__file__).resolve().parents[1]


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def load(results):
    rl, bl = defaultdict(list), defaultdict(list)
    for split in ("test", "ood"):
        for name, rows in json.loads((results / f"rl_{split}.json").read_text())["results"].items():
            rl[name.rsplit("_seed", 1)[0]].extend(rows)
        for name, rows in json.loads((results / f"baselines_{split}.json").read_text())["results"].items():
            bl[name].extend(rows)
    return rl, bl


def per_instance_ms(rows):
    """setting -> makespans, averaged over seeds for each instance."""
    acc = {}
    for r in rows:
        acc.setdefault(r["setting"], {}).setdefault(r["seed"], []).append(r["makespan"])
    return {s: [np.mean(v) for _, v in sorted(d.items())] for s, d in acc.items()}


def train_curves(results, out):
    fig, ax = plt.subplots(figsize=(CW, 1.55))
    for key, name in (("ours", "Ours"), ("attention_rl", "Attention-RL"), ("wo_topo_dist", "w/o topo. dist.")):
        ys = []
        for f in sorted((results / "training_curves").glob(f"{key}_seed*.csv")):
            d = np.loadtxt(f, delimiter=",", skiprows=1)
            fr, y = d[:, 0], d[:, 1]
            k = 25
            ys.append(np.convolve(np.pad(y, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid"))
        ys = np.array(ys)
        m, s, x = ys.mean(0), ys.std(0), fr / 1e6
        ax.plot(x, m, color=COL[name], lw=1.1, ls="--" if name.startswith("w/o") else "-", label=name)
        ax.fill_between(x, m - s, m + s, color=COL[name], alpha=0.2, lw=0)
    ax.set_xlabel("Training frames (M)")
    ax.set_ylabel("Episode return")
    ax.set_xlim(0, 10)
    ax.legend(loc="lower right", handlelength=1.6)
    fig.tight_layout(pad=0.2)
    save(fig, out, "fig_train")


def ms_box(rl, bl, out):
    methods = ["AVNR", "Greedy", "Attention-RL", "Ours"]
    data = {"AVNR": per_instance_ms(bl["AVNR"]), "Greedy": per_instance_ms(bl["Greedy"]),
            "Attention-RL": per_instance_ms(rl["attention_rl"]), "Ours": per_instance_ms(rl["ours"])}
    fig, axs = plt.subplots(1, 5, figsize=(TW, 1.45), sharey=True)
    for ax, s in zip(axs, SETTINGS):
        bp = ax.boxplot([data[m][s] for m in methods], widths=0.6, patch_artist=True, showfliers=False, whis=(0, 100),
                        medianprops=dict(color="white", lw=1.0), whiskerprops=dict(lw=0.6),
                        capprops=dict(lw=0.6), boxprops=dict(lw=0.6),
                        flierprops=dict(marker="o", ms=1.8, mew=0.3, mfc="none"))
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(COL[m])
        ax.set_xticks([]); ax.set_title(LABEL[s], fontsize=9, pad=2)
        ax.set_ylim(0, 210)
    axs[0].set_ylabel("MS")
    fig.legend(handles=[Patch(facecolor=COL[m], label=m) for m in methods],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.2)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.83), w_pad=0.4)
    save(fig, out, "fig_ms_box")


def ct_plot(results, bl, out):
    ct = {}
    for key, name in (("ours", "Ours"), ("attention_rl", "Attention-RL")):
        vals = defaultdict(list)
        for f in (results / "timing").glob(f"{key}_seed*.json"):
            for r in json.loads(f.read_text())["rows"]:
                vals[r["setting"]].append(r["ct_s"])
        ct[name] = [np.mean(vals[s]) for s in SETTINGS]
    for name in ("Greedy", "AVNR", "CTAS-D"):
        by = defaultdict(list)
        for r in bl[name]:
            by[r["setting"]].append(r["solve_time"])
        f = np.median if name == "Greedy" else np.mean
        ct[name] = [f(by[s]) for s in SETTINGS]
    fig, ax = plt.subplots(figsize=(CW, 1.6))
    x = np.arange(len(SETTINGS))
    for name in ("CTAS-D", "AVNR", "Attention-RL", "Ours", "Greedy"):
        ax.plot(x, ct[name], marker="o", ms=3, lw=1.0, color=COL[name], label=name)
    ax.set_yscale("log"); ax.set_ylabel("CT (s)")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[s] for s in SETTINGS])
    ax.tick_params(axis="x", pad=2)
    ax.set_ylim(5e-4, 200)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.32), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(pad=0.2)
    save(fig, out, "fig_ct")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rl, bl = load(args.results)
    train_curves(args.results, args.out)
    ms_box(rl, bl, args.out)
    ct_plot(args.results, bl, args.out)


if __name__ == "__main__":
    main()
