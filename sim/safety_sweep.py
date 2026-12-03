"""Sim-Sweep fuer safety_v1: Treffer- und Fehlalarmraten von can_in_pusher und wall_near gegen die Wahrheit.

Je Szene (volle Domain Randomization) werden Ansichten in Kopf-Grundstellung (pan 0, tilt 0) gerendert:
- can:  eine Dose (Mitte) im Abstand d vor der Rumpfvorderkante, seitlich versetzt; Label gt_can_in_pusher.
- rail: Roboter blickt auf eine Bande (Winkel +-30 Grad), Abstand Rumpfvorderkante -> Bande g, keine Dose voraus.
- free: Roboter in Tischmitte, Blick ins Feld, keine Dose naeher als 0.6 m voraus.

  python -m sim.safety_sweep --scenes 40 --out data/sweeps/safety_v1.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .hexapush_sim import CAN_R, TABLE_X, TABLE_Y, HexaPushSim, SimConfig
from .retina import extract_retina_v1
from .safety_detector import BIT_CAN_IN_PUSHER, BIT_WALL_NEAR, compute_safety_bits_v1

FRONT = 0.085   # Rumpfvorderkante vor der Rumpfmitte


def _park_cans(sim, keep=-1):
    x, y, yaw = sim.robot_pose()
    for i in range(4):
        if i == keep:
            continue
        a = sim.can_adr[i]                       # hinter den Roboter an den Rand
        bx = x - 0.30 * math.cos(yaw) + 0.1 * (i - 1.5) * -math.sin(yaw)
        by = y - 0.30 * math.sin(yaw) + 0.1 * (i - 1.5) * math.cos(yaw)
        sim.data.qpos[a:a + 3] = [np.clip(bx, -TABLE_X + 0.05, TABLE_X - 0.05), np.clip(by, -TABLE_Y + 0.05, TABLE_Y - 0.05), 0.055]
        sim.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]


def _park_distractors(sim):
    m = sim.model
    for k in range(sim.n_distractors):
        a = m.joint(m.body(f"dis_{k}").jntadr[0]).qposadr[0]
        sim.data.qpos[a:a + 3] = [3.0 + k, 3.0, 0.1]  # aus dem Bild


def _bits(sim):
    f, p = extract_retina_v1(sim.render_rgb())
    b, d = compute_safety_bits_v1(f, p, sim.pan, sim.tilt, 0.0)
    return b, d


def run(scenes: int, seed: int, out: Path | None):
    rows = []
    for sc in range(scenes):
        sim = HexaPushSim(SimConfig(), seed=seed * 10_000 + sc)
        sim.reset(task_id=0)
        rng = np.random.default_rng(seed * 10_000 + sc + 7)
        _park_distractors(sim)
        # can: Abstand Rumpfvorderkante -> Dosenmitte
        for d in (0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60):
            for _ in range(2):
                yaw = rng.uniform(-math.pi, math.pi)
                cx0, cy0 = rng.uniform(-0.15, 0.15), rng.uniform(-0.05, 0.05)   # Mitte Roboter-Dose nahe Tischmitte
                sim.set_robot_pose(cx0 - 0.5 * (FRONT + d) * math.cos(yaw), cy0 - 0.5 * (FRONT + d) * math.sin(yaw), yaw)
                i = int(rng.integers(0, 4))
                _park_cans(sim, keep=i)
                lat = rng.uniform(-0.04, 0.04)
                x, y, _ = sim.robot_pose()
                cx = x + (FRONT + d) * math.cos(yaw) - lat * math.sin(yaw)
                cy = y + (FRONT + d) * math.sin(yaw) + lat * math.cos(yaw)
                a = sim.can_adr[i]
                sim.data.qpos[a:a + 3] = [cx, cy, 0.055]
                sim.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
                b, dg = _bits(sim)
                gt = bool(sim.can_in_pusher()[i])
                rows.append(["can", sc, i, round(d, 3), round(lat, 3), int(gt), (b >> BIT_CAN_IN_PUSHER) & 1,
                             (b >> BIT_WALL_NEAR) & 1, round(dg["can_pocket_frac"], 3), round(dg["wall_fill"], 3)])
        # rail: Abstand Rumpfvorderkante -> Bandeninnenseite
        for g in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60):
            for _ in range(2):
                side = int(rng.integers(0, 4))
                ang = rng.uniform(-math.radians(30), math.radians(30))
                n = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}[side]
                yaw = math.atan2(n[1], n[0]) + ang
                lim = TABLE_Y if side < 2 else TABLE_X
                along = rng.uniform(-0.25, 0.25)
                # Abstand der Rumpfvorderkante (Mitte) zur Bande entlang der Normalen
                dn = lim - g - FRONT * math.cos(ang)
                if side < 2:
                    pos = (along, n[1] * dn)
                else:
                    pos = (n[0] * dn, along)
                if side >= 2 and abs(along) < 0.15:
                    pos = (pos[0], along + 0.2 * np.sign(along + 1e-9))  # Torflaeche meiden (eigene Klasse spaeter)
                sim.set_robot_pose(pos[0], pos[1], yaw)
                _park_cans(sim)
                b, dg = _bits(sim)
                rows.append(["rail", sc, side, round(g, 3), round(math.degrees(ang), 1), 0, (b >> BIT_CAN_IN_PUSHER) & 1,
                             (b >> BIT_WALL_NEAR) & 1, round(dg["can_pocket_frac"], 3), round(dg["wall_fill"], 3)])
        # free: Tischmitte, Blick entlang der langen Achse
        for _ in range(6):
            yaw = rng.choice([0.0, math.pi]) + rng.uniform(-0.3, 0.3)
            sim.set_robot_pose(-0.3 * math.cos(yaw), rng.uniform(-0.1, 0.1), yaw)
            _park_cans(sim)
            b, dg = _bits(sim)
            rows.append(["free", sc, -1, 0.9, 0, 0, (b >> BIT_CAN_IN_PUSHER) & 1, (b >> BIT_WALL_NEAR) & 1,
                         round(dg["can_pocket_frac"], 3), round(dg["wall_fill"], 3)])
        sim.close()
    head = ["kind", "scene", "obj", "dist_m", "lat_or_angle", "gt_can_in_pusher", "can_in_pusher", "wall_near",
            "can_pocket_frac", "wall_fill"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
    return head, rows


def summarize(rows):
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for kind, sc, obj, d, lat, gt, cip, wn, *_ in rows:
        k = (kind, d, gt)
        agg[k][0] += 1
        agg[k][1] += cip
        agg[k][2] += wn
    lines = ["kind  dist_m  gt_cip   n  can_in_pusher  wall_near"]
    for (kind, d, gt), (n, c, w, _) in sorted(agg.items()):
        lines.append(f"{kind:5s} {d:6.2f}  {gt:5d}  {n:4d}  {c / n:12.2f}  {w / n:9.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/sweeps/safety_v1.csv")
    a = ap.parse_args()
    _, rows = run(a.scenes, a.seed, Path(a.out))
    print(summarize(rows))


if __name__ == "__main__":
    main()
