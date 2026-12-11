"""Run continuous-execution episodes in parallel, one episode per device at a time.

Finished episodes are skipped, so a batch can be resumed.  The experiment of the paper:

    python continuous/run_batch.py --methods ours attention_rl greedy avnr --adapter on --devices cuda:0 cuda:1
    python continuous/run_batch.py --methods ours --adapter off --devices cuda:0 cuda:1
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["ours", "attention_rl", "greedy", "avnr"])
    ap.add_argument("--adapter", choices=["on", "off"], default="on")
    ap.add_argument("--setting", default="50_5x3")
    ap.add_argument("--instances", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--schedule-dir", type=Path, default=ROOT / "results" / "continuous" / "schedules")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "continuous" / "episodes")
    ap.add_argument("--devices", nargs="+", default=["cuda:0"])
    args = ap.parse_args()

    import json
    jobs = []
    for method in args.methods:
        recs = json.loads((args.schedule_dir / f"{args.setting}_{method}.json").read_text())["instances"]
        for k in args.instances:
            out = args.out_dir / f"{args.setting}_{method}_adapter{args.adapter}" / f"seed{recs[k]['instance']['seed']}.json"
            if not out.exists():
                jobs.append((method, k))
    log_dir = args.out_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} episodes to run on {len(args.devices)} devices", flush=True)
    free = queue.Queue()
    for d in args.devices:
        free.put(d)
    t0 = time.time()

    def run(job):
        method, k = job
        dev = free.get()
        log = log_dir / f"{args.setting}_{method}_adapter{args.adapter}_{k}.log"
        cmd = [sys.executable, str(ROOT / "continuous" / "run_continuous.py"), "--method", method,
               "--adapter", args.adapter, "--setting", args.setting, "--instances", str(k),
               "--schedule-dir", str(args.schedule_dir), "--out-dir", str(args.out_dir), "--device", dev]
        with log.open("w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        free.put(dev)
        print(f"[{time.time() - t0:7.0f}s] {method} adapter={args.adapter} instance {k} rc={rc}", flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        rcs = list(pool.map(run, jobs))
    print(f"done: {sum(r == 0 for r in rcs)}/{len(rcs)} ok in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
