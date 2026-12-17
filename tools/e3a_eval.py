"""Offline benchmark for E3a (spatial memory, wiki/19, SPEC v0.3 §7.5): how well does the robot know where it is and
where the cans are, from its own camera and its own steps only, measured against the overhead camera (overhead_v1).

Replays recorded live_fsm episodes (frames, head angles, executed actions) through a NetResearch encoder (range head
`cls` as live) and feeds the percepts to an E3a variant step by step.

Variants (--variants); the first two take no ground truth at all:
    ekf_unanchored  starts near the table midpoint with unknown heading (12 yaw hypotheses); pose_valid only after the
                    first accepted goal fix, scored only while valid (pose_valid_share reports how often)
    ekf_prior       weak home prior (0, 0, yaw_home), sd 0.15 m / 30 deg; yaw_home = 0 for target goal A (task even),
                    pi for goal B (task odd)
    ekf_gtinit      diagnostic only: true first pose, then as ekf_*; measures drift, not a candidate
    dr_gtinit       diagnostic only: true first pose, dead reckoning (MOTION_LIVE x amount_cycles) without fixes
Pose: EKF per yaw hypothesis with range/bearing fixes on the fixed goals A/B (robot.target_memory.PoseFilter).
Cans: the world can map of the PoseFilter (sightings placed through the estimated pose, carried in the pusher).

Masks (§7.5.2): pose on gt_valid & |gt_dt_ms| <= 60; cans on gt_cans_valid & t < GT_BAD_FROM.
Measures (§7.5.3), overall and per phase (capture / home):
    pose_cm med/p90, yaw_deg med/p90, pose_valid_share, pose_cov90 (truth inside the 90 % ellipse of cov_pose, x/y/yaw)
    can_cm med/p90 for cans seen this step (in_view) and remembered out of view <= 15 steps (oov15),
    can_recall (known among cans with valid truth), can_fpr (known but > 25 cm off)
--split test keeps the held-out series vh12-vh14 + vt01-vt04 (episode stamp >= 1797438600), train the rest.

    cd NetResearch && .venv/Scripts/python.exe C:/.../HexaPush/tools/e3a_eval.py --encoder v17t --split test \
        --files "C:/.../live_fsm/*.npz"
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
from robot.target_memory import MOTION_LIVE, MOTION_TRAIN, PoseFilter, PoseParams, with_range  # noqa: E402

PARAMS = PoseParams()

# (episode name fragment, can index, first bad frame): overhead truth artefacts (NetResearch GT_BAD_FROM, SPEC §7.5)
GT_BAD_FROM = [("task2_1797451140", 3, 16)]
TEST_FROM_STAMP = 1797438600      # vh12 onwards: held out (SPEC §7.5.1)
PHASES = ("capture", "home")
CHI2_3_90 = 6.251                 # 90 % quantile, 3 dof
FPR_M = 0.25
OOV_MAX = 15


def stamp(name: str) -> int:
    try:
        return int(Path(name).stem.split("_")[-1])
    except ValueError:
        return 0


def gt_masks(z, name: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(z["action_id"])
    ok_r = np.asarray(z["gt_valid"], bool) & np.all(np.isfinite(z["gt_robot_xy_yaw"]), -1)
    if "gt_dt_ms" in z.files:
        ok_r &= np.abs(np.nan_to_num(z["gt_dt_ms"], nan=1e9)) <= 60.0
    ok_c = np.asarray(z["gt_cans_valid"], bool) & np.all(np.isfinite(z["gt_cans_xy"]), -1)
    for frag, k, t0 in GT_BAD_FROM:
        if frag in name:
            ok_c[t0:, k] = False
    return ok_r[:n], ok_c[:n]


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def make_filter(var: str, z, ok_r) -> tuple[PoseFilter, int]:
    """The variant's filter and the first step it runs from."""
    if var == "ekf_unanchored":
        return PoseFilter(PARAMS), 0
    if var == "ekf_prior":
        yaw_home = 0.0 if int(z["task_id"][0]) % 2 == 0 else math.pi
        return PoseFilter(PARAMS, init=[0.0, 0.0, yaw_home], init_sd=(0.15, 30.0)), 0
    t0 = int(np.argmax(ok_r))
    return PoseFilter(PARAMS, init=z["gt_robot_xy_yaw"][t0].astype(float), correct=var != "dr_gtinit"), t0


def run_variant(var: str, z, pc: dict, ok_r) -> dict:
    n = len(z["action_id"])
    pan, tilt = z["head_pan_deg"], z["head_tilt_deg"]
    act = z["action_id"]
    cyc = z["amount_cycles"] if "amount_cycles" in z.files else np.ones(n)
    pf, t0 = make_filter(var, z, ok_r)
    out = {"pose": np.full((n, 3), np.nan), "cov": np.full((n, 3, 3), np.nan), "valid": np.zeros(n, bool),
           "can": np.full((n, 4, 2), np.nan), "known": np.zeros((n, 4), bool), "age": np.full((n, 4), 10 ** 6)}
    for t in range(t0, n):
        pos = with_range(pc["pos"][t], pc["dist_cls"][t]) if "dist_cls" in pc else pc["pos"][t]
        pf.observe(pos, pc["vis"][t], float(pan[t]), float(tilt[t]))
        out["pose"][t], out["cov"][t], out["valid"][t] = pf.pose, pf.cov, pf.pose_valid
        out["can"][t], out["known"][t], out["age"][t] = pf.cans_world(), pf.cans_known(), pf.can_age
        pf.move(int(act[t]), float(cyc[t]))
    return out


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
    run = np.all(np.isfinite(est["pose"]), -1)
    for scope in ("all",) + PHASES:
        sm = ok_r & run & ((ph == scope) if scope != "all" else True)
        if not sm.any():
            continue
        acc.add(f"{var}|{scope}|valid", est["valid"][sm].astype(float))
        m = sm & est["valid"]
        if m.any():
            e = np.concatenate([gt[m, :2] - est["pose"][m, :2], wrap(gt[m, 2] - est["pose"][m, 2])[:, None]], -1)
            acc.add(f"{var}|{scope}|pose_cm", 100 * np.hypot(e[:, 0], e[:, 1]))
            acc.add(f"{var}|{scope}|yaw_deg", np.degrees(np.abs(e[:, 2])))
            d2 = np.einsum("ni,nij,nj->n", e, np.linalg.inv(est["cov"][m]), e)
            acc.add(f"{var}|{scope}|cov90", (d2 <= CHI2_3_90).astype(float))
        cm = ok_c & (((ph == scope) if scope != "all" else np.ones(len(gt), bool)) & run & est["valid"])[:, None]
        K = est["known"]
        acc.add(f"{var}|{scope}|recall", K[cm].astype(float))
        sel = cm & K
        if sel.any():
            err = np.hypot(*(est["can"][sel] - z["gt_cans_xy"][sel]).T)
            acc.add(f"{var}|{scope}|fpr", (err > FPR_M).astype(float))
            age = est["age"][sel]
            acc.add(f"{var}|{scope}|can_cm_view", 100 * err[age == 0])
            acc.add(f"{var}|{scope}|can_cm_oov15", 100 * err[(age > 0) & (age <= OOV_MAX)])


def q(v, p):
    return f"{np.percentile(v, p):5.1f}" if len(v) else "  -  "


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--files", nargs="+", required=True, help="episode npz files or globs")
    ap.add_argument("--split", choices=("all", "train", "test"), default="all")
    ap.add_argument("--variants", default="ekf_unanchored,ekf_prior,ekf_gtinit,dr_gtinit")
    ap.add_argument("--netresearch", type=Path, default=HEXAPUSH_ROOT.parent / "NetResearch")
    ap.add_argument("--cache", type=Path, default=HEXAPUSH_ROOT / "data" / "range_compare_cache")
    ap.add_argument("--motion", choices=("live", "train"), default="train")
    ap.add_argument("--r-range", default="0.03,0.08", help="range sd: abs m, rel share of the range")
    ap.add_argument("--r-bear", type=float, default=6.0)
    ap.add_argument("--near-bear", type=float, default=30.0)
    a = ap.parse_args()
    global PARAMS
    r0, r1 = map(float, a.r_range.split(","))
    PARAMS = PoseParams(motion=MOTION_TRAIN if a.motion == "train" else MOTION_LIVE, r_range=r0, r_range_rel=r1,
                        r_bear_deg=a.r_bear, near_bear_deg=a.near_bear)
    sys.path.insert(0, str(a.netresearch))
    from range_compare import percepts

    files = sorted({f for g in a.files for f in glob.glob(g)})
    if a.split == "test":
        files = [f for f in files if stamp(f) >= TEST_FROM_STAMP]
    elif a.split == "train":
        files = [f for f in files if stamp(f) < TEST_FROM_STAMP]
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
    print(f"episodes {n_ep}  encoder {a.encoder}  split {a.split}")
    print("variant         scope    n_steps valid | pose cm med  p90 | yaw med  p90 | cov90 | can cm view med p90"
          " | oov15 med p90 | recall  fpr")
    for v in variants:
        for scope in ("all",) + PHASES:
            g = lambda k: acc.get(f"{v}|{scope}|{k}")  # noqa: E731
            vd, p, y = g("valid"), g("pose_cm"), g("yaw_deg")
            if not len(vd):
                continue
            print(f"{v:15s} {scope:8s} {len(vd):7d} {vd.mean():5.2f} | {q(p, 50)} {q(p, 90)} | {q(y, 50)} {q(y, 90)}"
                  f" | {g('cov90').mean() if len(g('cov90')) else float('nan'):5.2f}"
                  f" | {q(g('can_cm_view'), 50)} {q(g('can_cm_view'), 90)} | {q(g('can_cm_oov15'), 50)}"
                  f" {q(g('can_cm_oov15'), 90)} | {g('recall').mean() if len(g('recall')) else float('nan'):5.2f}"
                  f" {g('fpr').mean() if len(g('fpr')) else float('nan'):5.2f}")


if __name__ == "__main__":
    main()
