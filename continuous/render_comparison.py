"""Animate two continuous-execution episodes of the same schedule side by side
(passage-contention adapter ON vs OFF) and write a GIF.

    python continuous/render_comparison.py \
        outputs/continuous/episodes/50_5x3_ours_adapteron/seed901010.json \
        outputs/continuous/episodes/50_5x3_ours_adapteroff/seed901010.json \
        --out media/adapter_on_off.gif

The episodes must come from continuous/run_continuous.py (they carry the robot
trajectories).  Robots are drawn in species colours with a short trail; a
yellow ring marks a robot held by the adapter.  Single-lane passages are amber
when idle, blue when the adapter has fixed a travel direction, and magenta
while robots travel through them in opposite directions (head-on).  Squares at
a plaza are its tasks: grey = waiting, orange = in service, green = finished.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SPECIES = [(42, 111, 219), (209, 73, 91), (46, 147, 60), (142, 90, 200), (224, 142, 11)]
BG = (255, 255, 255)
FREE = (246, 247, 248)
OCC = (72, 82, 94)
AMBER = (222, 150, 20)
ACTIVE = (31, 119, 180)
HEADON = (214, 39, 160)
YELLOW = (255, 196, 0)
INK = (23, 33, 47)
MUTED = (100, 112, 130)
TASK = {"wait": (165, 172, 182), "service": (240, 140, 0), "done": (46, 160, 67)}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


class Episode:
    def __init__(self, path: Path, schedule_dir: Path, layout_dir: Path, layout: str, setting: str, method: str):
        self.res = json.loads(path.read_text())
        sched = json.loads((schedule_dir / f"{setting}_{method}.json").read_text())
        rec = next(r for r in sched["instances"] if r["instance"]["seed"] == self.res["seed"])
        ng = len(rec["instance"]["topology_spec"]["gates"]) // 4
        self.geom = json.loads((layout_dir / f"{layout.format(ng=ng)}.json").read_text())
        self.occ = np.load(layout_dir / self.geom["raster"]["file"])
        self.origin = np.asarray(self.geom["raster"]["origin"])
        self.mres = float(self.geom["raster"]["resolution"])
        self.species = rec["schedule"]["agent_species"]
        self.task_node = [int(v) for v in rec["instance"]["task_topo_nodes"]]
        self.traj = {int(k): np.asarray(v, dtype=np.float64) for k, v in self.res["trajectories"].items() if v}
        self.log = [tuple(e) for e in self.res.get("adapter_log", [])]
        self.waits = [(w[0], w[3], w[4]) for w in self.res.get("adapter_waits", []) + self.res.get("prehold_waits", [])]
        self.headon = [(a, np.inf if b is None else b, pid) for a, b, pid in self.res.get("headon_log", [])]
        self.makespan_s = self.res["makespan_s"]

    def setup(self, width: int):
        hm, wm = self.occ.shape
        self.scale = width / (wm * self.mres)            # pixels per metre
        img = np.where(self.occ[::-1, :, None], np.array(OCC, np.uint8), np.array(FREE, np.uint8))
        self.map = Image.fromarray(img).resize((width, int(round(hm * self.mres * self.scale))), Image.BOX)

    def px(self, q, x0, y0):
        return (x0 + (q[0] - self.origin[0]) * self.scale,
                y0 + self.map.size[1] - (q[1] - self.origin[1]) * self.scale)

    def passage_state(self, t):
        state = {}
        for tt, pid, ev, d, _ in self.log:
            if tt > t:
                break
            state[pid] = d if ev == "claim" else (0 if ev == "release" else state.get(pid, 0))
        return state

    def robot_pos(self, i, t):
        tr = self.traj[i]
        if t > tr[-1, 0] + 0.5:
            return None
        if t <= tr[0, 0]:
            return tr[0, 1:]
        k = min(max(int(np.searchsorted(tr[:, 0], t)), 1), len(tr) - 1)
        t0, t1 = tr[k - 1, 0], tr[k, 0]
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return (1 - a) * tr[k - 1, 1:] + a * tr[k, 1:]


def draw_panel(img, dr, ep: Episode, t: float, x0: int, y0: int, label: str, fonts):
    f_small, f_mid, f_bold = fonts
    img.paste(ep.map, (x0, y0))
    state = ep.passage_state(t)
    headon_now = {pid for a, b, pid in ep.headon if a <= t < b}
    for pid, ps in ep.geom["passages"].items():
        pts = [ep.px(q, x0, y0) for q in ps["passage_line"]]
        if pid in headon_now:
            dr.line(pts, fill=HEADON, width=9)
        elif state.get(pid, 0):
            dr.line(pts, fill=ACTIVE, width=5)
        else:
            dr.line(pts, fill=AMBER, width=3)

    by_node = {}
    for j, node in enumerate(ep.task_node):
        by_node.setdefault(node, []).append(j)
    sq = 6
    for node, tasks in by_node.items():
        nd = ep.geom["nodes"][str(node)]
        cx, cy = ep.px(nd["xy"], x0, y0)
        bx = cx - (len(tasks) * (sq + 2) - 2) / 2
        by = cy - nd["radius"] * ep.scale - sq - 3
        for k, j in enumerate(sorted(tasks)):
            s, f = ep.res["task_start_s"][j], ep.res["task_finish_s"][j]
            col = TASK["done"] if f is not None and f <= t else TASK["service"] if s is not None and s <= t else TASK["wait"]
            dr.rectangle([bx + k * (sq + 2), by, bx + k * (sq + 2) + sq, by + sq], fill=col, outline=INK)

    held = {i for i, a, b in ep.waits if a <= t < b}
    r = 6
    for i, tr in ep.traj.items():
        if t > tr[-1, 0] + 0.5:
            continue
        sel = tr[(tr[:, 0] <= t) & (tr[:, 0] >= t - 30.0)]
        if len(sel) >= 2:
            col = SPECIES[ep.species[i] % len(SPECIES)]
            dr.line([ep.px(q[1:], x0, y0) for q in sel], fill=tuple(int(0.4 * c + 0.6 * 255) for c in col), width=2)
    for i in ep.traj:
        q = ep.robot_pos(i, t)
        if q is None:
            continue
        x, y = ep.px(q, x0, y0)
        if i in held:
            dr.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], outline=YELLOW, width=3)
        dr.ellipse([x - r, y - r, x + r, y + r], fill=SPECIES[ep.species[i] % len(SPECIES)], outline=INK)

    w = ep.map.size[0]
    dr.text((x0 + w / 2, y0 - 34), label, fill=INK, font=f_bold, anchor="mm")
    n = len(ep.res["task_finish_s"])
    done = sum(1 for f in ep.res["task_finish_s"] if f is not None and f <= t)
    n_headon = sum(1 for a, _, _ in ep.headon if a <= t)
    yb = y0 + ep.map.size[1] + 16
    dr.text((x0, yb), f"tasks finished {done}/{n}", fill=INK, font=f_mid, anchor="lm")
    dr.text((x0 + w, yb), f"head-on encounters {n_headon}", fill=HEADON if n_headon else INK, font=f_mid,
            anchor="rm")
    if ep.makespan_s is not None and t >= ep.makespan_s:
        dr.text((x0 + w / 2, yb + 26), f"all tasks finished at {ep.makespan_s:.0f} s", fill=TASK["done"],
                font=f_bold, anchor="mm")


def legend(dr, x, y, fonts):
    f_small = fonts[0]
    items = [("robot", None), ("held by adapter", "held"), ("passage idle", AMBER),
             ("direction fixed", ACTIVE), ("head-on", HEADON),
             ("task waiting", TASK["wait"]), ("in service", TASK["service"]), ("finished", TASK["done"])]
    for text, kind in items:
        if kind is None:
            dr.ellipse([x, y - 5, x + 10, y + 5], fill=SPECIES[0], outline=INK)
            x += 16
        elif kind == "held":
            dr.ellipse([x - 2, y - 7, x + 12, y + 7], outline=YELLOW, width=3)
            dr.ellipse([x + 1, y - 4, x + 9, y + 4], fill=(150, 150, 150), outline=INK)
            x += 18
        elif text.startswith("task") or text in ("in service", "finished"):
            dr.rectangle([x, y - 4, x + 8, y + 4], fill=kind, outline=INK)
            x += 14
        else:
            dr.line([(x, y), (x + 24, y)], fill=kind, width=5)
            x += 30
        dr.text((x, y), text, fill=INK, font=f_small, anchor="lm")
        x += dr.textlength(text, font=f_small) + 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("on", type=Path, help="episode with the adapter on")
    ap.add_argument("off", type=Path, help="episode with the adapter off")
    ap.add_argument("--method", default="ours")
    ap.add_argument("--setting", default="50_5x3")
    ap.add_argument("--schedule-dir", type=Path, default=ROOT / "results" / "continuous" / "schedules")
    ap.add_argument("--layout-dir", type=Path, default=ROOT / "data" / "layouts")
    ap.add_argument("--layout", default="cross_ng{ng}_s12_r3.0")
    ap.add_argument("--speed", type=float, default=50.0, help="playback speed (x real time)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--panel-width", type=int, default=560)
    ap.add_argument("--out", type=Path, default=ROOT / "media" / "adapter_on_off.gif")
    args = ap.parse_args()

    eps = [Episode(p, args.schedule_dir, args.layout_dir, args.layout, args.setting, args.method)
           for p in (args.on, args.off)]
    assert eps[0].res["seed"] == eps[1].res["seed"], "both episodes must execute the same schedule"
    for ep in eps:
        ep.setup(args.panel_width)
    fonts = (font(13), font(15), font(17, True))
    gap, top, side = 40, 92, 20
    width = 2 * args.panel_width + gap + 2 * side
    height = top + max(ep.map.size[1] for ep in eps) + 92
    n_tasks, n_robots = len(eps[0].task_node), len(eps[0].species)
    t_end = max(ep.makespan_s or ep.res["sim_time_s"] for ep in eps) + 10.0
    times = np.arange(0.0, t_end, args.speed / args.fps)

    frames = []
    for t in times:
        img = Image.new("RGB", (width, height), BG)
        dr = ImageDraw.Draw(img)
        dr.text((width / 2, 18), f"Same schedule (Ours, {n_tasks} tasks, {n_robots} robots), "
                                 f"continuous execution   t = {t:4.0f} s   ({args.speed:g}x)",
                fill=INK, font=fonts[1], anchor="mm")
        for k, (ep, label) in enumerate(zip(eps, ("Passage adapter ON", "Passage adapter OFF"))):
            draw_panel(img, dr, ep, float(t), side + k * (args.panel_width + gap), top, label, fonts)
        legend(dr, side, height - 16, fonts)
        frames.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames += [frames[-1]] * (3 * args.fps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0,
                   optimize=True)
    print(f"{args.out}: {len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
