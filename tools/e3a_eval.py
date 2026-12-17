"""Offline benchmark for E3a (spatial memory, wiki/19): how well does the robot know where it is and where the cans are,
from its own camera and its own steps only, measured against the overhead camera (overhead_v1 ground truth).

Replays recorded live_fsm episodes (frames, head angles, executed actions) through a NetResearch encoder (range head
`cls` as live) and feeds the percepts to an E3a variant step by step. Nothing of the ground truth goes into the
estimate except, in the `gtinit` modes, the robot's pose in the first valid frame (to measure drift alone).

Variants (--variants):
    dr_gtinit    dead reckoning (MOTION_LIVE x amount_cycles) from the true first pose; no correction
    ekf_gtinit   the same plus goal sightings (fixed goals A/B at (-+0.75, 0)) as range/bearing fixes (robot.target_memory.PoseFilter)
    ekf_home     no truth at all: starts at the table midpoint with unknown heading and resolves it from the goals
Cans: robot-frame memory (robot.target_memory.ObjectMemory, as live) carried into the world frame with the estimated
pose (`mem`), and the world-frame can map of the variant (`map`).

Measures, per phase (capture / release / home) and overall:
    pose_cm_med / pose_cm_p90 / yaw_deg_med        robot pose error
    can_cm_med / can_cm_p90                        error of every can the variant reports as known (world frame)
    can_known                                      fraction of (step, can) pairs with valid truth the variant knows
Ground-truth masks: gt_valid, gt_cans_valid, and per-episode GT_BAD_FROM (frames from which one can's truth is an
overhead artefact, e.g. a colour swap).

    cd NetResearch && .venv/Scripts/python.exe C:/.../HexaPush/tools/e3a_eval.py --encoder v17t --files "C:/.../live_fsm/*.npz"
Percepts are cached per encoder (same cache as tools/range_compare.py).
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HEXAPUSH_ROOT))
sys.path.insert(0, str(HEXAPUSH_ROOT / "tools"))
from robot.target_memory import GOALS_XY, ObjectMemory, PoseFilter, with_range  # noqa: E402

# (episode name fragment, can index, first bad frame): overhead truth artefacts (NetResearch GT_BAD_FROM)
GT_BAD_FROM = [("task2_1797451140", 3, 16)]

PHASES = ("capture", "release", "home")


def gt_masks(z, name: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(z["action_id"])
    ok_r = np.asarray(z["gt_valid"], bool) & np.all(np.isfinite(z["gt_robot_xy_yaw"]), -1)
    ok_c = np.asarray(z["gt_cans_valid"], bool) & np.all(np.isfinite(z["gt_cans_xy"]), -1)
    for frag, k, t0 in GT_BAD_FROM:
        if frag in name:
            ok_c[t0:, k] = False
    return ok_r[:n], ok_c[:n]


def wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def to_world(pose, rel):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    rel = np.asarray(rel, float)
    return np.stack([x + c * rel[:, 0] - s * rel[:, 1], y + s * rel[:, 0] + c * rel[:, 1]], -1)


def run_variant(var: str, z, pc: dict, ok_r) -> dict:
    """Per-step estimates: pose [n,3], cans world [n,4,2] and known [n,4] for the memory and the map read-out."""
    n = len(z["action_id"])
    pos = np.stack([with_range(pc["pos"][t], pc["dist_cls"][t]) for t in range(n)]) if "dist_cls" in pc else pc["pos"]
    vis = pc["vis"]
    pan, tilt = z["head_pan_deg"], z["head_tilt_deg"]
    act, cyc = z["action_id"], z["amount_cycles"] if "amount_cycles" in z.files else np.ones(n)
    gt = z["gt_robot_xy_yaw"]
    t0 = int(np.argmax(ok_r)) if ok_r.any() else 0
    if var.endswith("gtinit"):
        init = gt[t0].astype(float)
    else:
        init = None
    pf = PoseFilter(init=init, correct=not var.startswith("dr"))
    mem = ObjectMemory()
    P = np.full((n, 3), np.nan)
    Cm = np.full((n, 4, 2), np.nan)
    Km = np.zeros((n, 4), bool)
    Cw = np.full((n, 4, 2), np.nan)
    Kw = np.zeros((n, 4), bool)
    for t in range(n):
        if var.endswith("gtinit") and t < t0:
            continue
        pf.observe(pos[t], vis[t], float(pan[t]), float(tilt[t]))
        mpos, shown = mem.observe(pos[t], vis[t], float(pan[t]), float(tilt[t]))
        P[t] = pf.pose
        Cm[t] = to_world(pf.pose, mpos[:4])
        Km[t] = mem.known[:4] & (mem.conf[:4] > mem.p.off)
        Cw[t], Kw[t] = pf.cans_world(), pf.cans_known()
        a, c = int(act[t]), float(cyc[t])
        pf.move(a, c)
        mem.move(a, c)
    return {"pose": P, "mem": (Cm, Km), "map": (Cw, Kw)}


class Acc:
    def __init__(self):
        self.d: dict[str, list] = {}

    def add(self, k, v):
        self.d.setdefault(k, []).extend(np.ravel(v).tolist())

    def get(self, k):
        return np.asarray(self.d.get(k, []), float)


def score(acc: Acc, var: str, z, est: dict, ok_r, ok_c) -> None:
    gt = z["gt_robot_xy_yaw"]
    ph = np.asarray(z["phase"]) if "phase" in z.files else np.full(len(gt), "capture")
    P = est["pose"]
    have = ok_r & np.all(np.isfinite(P), -1)
    for scope in ("all",) + PHASES:
        m = have if scope == "all" else have & (ph == scope)
        if not m.any():
            continue
        acc.add(f"{var}|{scope}|pose_cm", 100 * np.hypot(*(P[m, :2] - gt[m, :2]).T))
        acc.add(f"{var}|{scope}|yaw_deg", np.abs(wrap_deg(np.degrees(P[m, 2] - gt[m, 2]))))
        for src in ("mem", "map"):
            C, K = est[src]
            cm = ok_c & m[:, None]
            acc.add(f"{var}:{src}|{scope}|can_known", K[cm].astype(float))
            sel = cm & K & np.all(np.isfinite(C), -1)
            if sel.any():
                acc.add(f"{var}:{src}|{scope}|can_cm", 100 * np.hypot(*(C[sel] - z["gt_cans_xy"][sel]).T))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--files", nargs="+", required=True, help="episode npz files or globs")
    ap.add_argument("--variants", default="dr_gtinit,ekf_gtinit,ekf_home")
    ap.add_argument("--netresearch", type=Path, default=HEXAPUSH_ROOT.parent / "NetResearch")
    ap.add_argument("--cache", type=Path, default=HEXAPUSH_ROOT / "data" / "range_compare_cache")
    a = ap.parse_args()
    sys.path.insert(0, str(a.netresearch))
    from range_compare import percepts

    files = sorted({f for g in a.files for f in glob.glob(g)})
    variants = a.variants.split(",")
    acc = Acc()
    n_ep = 0
    for f in files:
        z = np.load(f)
        if "gt_robot_xy_yaw" not in z.files:
            continue
        name = Path(f).name
        ok_r, ok_c = gt_masks(z, name)
        if not ok_r.any():
            continue
        pc = percepts(a.encoder, z, a.cache, name)
        n_ep += 1
        for v in variants:
            score(acc, v, z, run_variant(v, z, pc, ok_r), ok_r, ok_c)
    print(f"episodes {n_ep}  encoder {a.encoder}")
    for v in variants:
        for scope in ("all",) + PHASES:
            p, y = acc.get(f"{v}|{scope}|pose_cm"), acc.get(f"{v}|{scope}|yaw_deg")
            if not len(p):
                continue
            line = (f"{v:11s} {scope:8s} n {len(p):6d}  pose cm med {np.median(p):5.1f} p90 {np.percentile(p, 90):5.1f}"
                    f"  yaw med {np.median(y):5.1f}")
            for src in ("mem", "map"):
                k, c = acc.get(f"{v}:{src}|{scope}|can_known"), acc.get(f"{v}:{src}|{scope}|can_cm")
                if len(k):
                    line += f" | {src} known {k.mean():.2f}"
                    line += f" can cm med {np.median(c):5.1f} p90 {np.percentile(c, 90):5.1f}" if len(c) else ""
            print(line)


if __name__ == "__main__":
    main()
