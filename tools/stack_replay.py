"""Offline dry run of live_fsm --home-stack on recorded live episodes (architect condition 2, 2026-12-17).

For each episode the planner stack runs exactly as live_fsm would run it: E3a (PoseFilter, MOTION_TRAIN, unanchored,
pan gate) observes every frame from the start and takes the executed action as ego-motion; in the home phase the stack
also decides (E3b SingleCanToGoal -> E2 -> E1) what it would do. The robot's motion stays the recorded one (the home
phase of the recordings was steered by the overhead camera), so the decisions are compared, not executed.

Reported per episode and in total, against the overhead truth (SPEC 7.5 masks: gt_valid, |gt_dt_ms| <= 60):
    pose error at the start of the home phase and over the home phase, valid share,
    agreement of the stack's action with the executed one (same class: walk / turn left / turn right / back / stop),
    E1 vetoes, and whether the stack would report done while the truth is within 10 cm of the midpoint.

    python tools/stack_replay.py --encoder v17t --files "data/episodes/live_fsm/live_fsm_live_task*_17975*.npz"
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from pathlib import Path

import numpy as np

HEXAPUSH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HEXAPUSH))

from robot.planner.contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, LOCOMOTION, STOP, TURN_LEFT,  # noqa: E402
                                     TURN_RIGHT, CaptureState, wrap)
from robot.planner.e3b_experts import SingleCanToGoal  # noqa: E402
from robot.planner.stack import PlannerStack  # noqa: E402
from robot.target_memory import MOTION_TRAIN, PoseFilter, PoseParams, with_range  # noqa: E402

CLASS = {FORWARD: "walk", ARC_LEFT: "walk", ARC_RIGHT: "walk", TURN_LEFT: "left", TURN_RIGHT: "right",
         BACKWARD: "back", STOP: "stop"}


def replay(z, pc, fix_pan: float | None) -> dict:
    n = len(z["action_id"])
    task = int(z["task_id"][0])
    act, ph = z["action_id"], z["phase"]
    cyc = z["amount_cycles"] if "amount_cycles" in z.files else np.ones(n)
    pan, tilt = z["head_pan_deg"], z["head_tilt_deg"]
    sb = z["safety_bits"] if "safety_bits" in z.files else np.zeros(n, int)
    stk = PlannerStack(SingleCanToGoal(task), PoseFilter(PoseParams(motion=MOTION_TRAIN)), fix_pan_max_deg=fix_pan)
    gt = z["gt_robot_xy_yaw"]
    ok = z["gt_valid"].astype(bool) & (np.abs(z["gt_dt_ms"]) <= 60)
    out = {"err": [], "yaw": [], "valid": [], "agree": [], "veto": 0, "home_steps": 0, "h0_err": None,
           "done_true": None}
    for t in range(n):
        pos = with_range(pc["pos"][t], pc["dist_cls"][t]) if "dist_cls" in pc else pc["pos"][t]
        stk.observe(pos, pc["vis"][t], float(pan[t]), float(tilt[t]))
        if ph[t] == "home":
            if stk.expert.phase not in ("home", "home_face", "look", "localize"):
                stk.expert.phase = "home"
            a = stk.decide(float(pan[t]), CaptureState(pixel_any_in_pusher=bool((int(sb[t]) >> 2) & 1)))
            out["home_steps"] += 1
            out["veto"] += stk.last[3] is not None
            out["agree"].append(CLASS.get(a, "look") == CLASS.get(int(act[t]), "look"))
            if ok[t]:
                e = math.hypot(*(stk.pf.pose[:2] - gt[t, :2]))
                if out["h0_err"] is None:
                    out["h0_err"] = e
                out["err"].append(e)
                out["yaw"].append(abs(math.degrees(wrap(stk.pf.pose[2] - gt[t, 2]))))
                out["valid"].append(stk.pf.pose_valid)
                if stk.last[0].hold_stop and out["done_true"] is None:
                    out["done_true"] = math.hypot(*gt[t, :2])
        stk.executed(int(act[t]), float(cyc[t]) if int(act[t]) in LOCOMOTION else 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", required=True)
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--fix-pan", type=float, default=7.5, help="pan gate; <= 0 switches it off")
    ap.add_argument("--cache", type=Path, default=HEXAPUSH / "data" / "range_compare_cache")
    ap.add_argument("--netresearch", default=str(HEXAPUSH.parent / "NetResearch"))
    a = ap.parse_args()
    sys.path.insert(0, a.netresearch)
    from tools.range_compare import percepts
    files = sorted(glob.glob(a.files))
    tot = {"err": [], "yaw": [], "valid": [], "agree": [], "veto": 0, "home_steps": 0, "h0": [], "done": []}
    for f in files:
        z = np.load(f, allow_pickle=True)
        if "gt_robot_xy_yaw" not in z.files or "home" not in set(z["phase"].tolist()):
            continue
        pc = percepts(a.encoder, z, a.cache, os.path.basename(f))
        o = replay(z, pc, a.fix_pan if a.fix_pan > 0 else None)
        for k in ("err", "yaw", "valid", "agree"):
            tot[k] += o[k]
        tot["veto"] += o["veto"]
        tot["home_steps"] += o["home_steps"]
        if o["h0_err"] is not None:
            tot["h0"].append(o["h0_err"])
        if o["done_true"] is not None:
            tot["done"].append(o["done_true"])
        name = os.path.basename(f)[len("live_fsm_live_"):-4]
        print(f"{name:24s} home {o['home_steps']:3d} | pose at home start "
              f"{100 * o['h0_err'] if o['h0_err'] is not None else float('nan'):5.1f} cm | home pose med "
              f"{100 * np.median(o['err']) if o['err'] else float('nan'):5.1f} cm yaw "
              f"{np.median(o['yaw']) if o['yaw'] else float('nan'):5.1f} | agree "
              f"{np.mean(o['agree']) if o['agree'] else float('nan'):.2f} | veto {o['veto']:2d} | done at "
              f"{'%.1f cm' % (100 * o['done_true']) if o['done_true'] is not None else '-'}")
    if not tot["err"]:
        print("no home phases with overhead truth")
        return
    e, y = 100 * np.asarray(tot["err"]), np.asarray(tot["yaw"])
    print(f"\n{len(tot['h0'])} episodes, {tot['home_steps']} home steps | pose at home start med "
          f"{100 * np.median(tot['h0']):.1f} p90 {100 * np.percentile(tot['h0'], 90):.1f} cm | home pose med "
          f"{np.median(e):.1f} p90 {np.percentile(e, 90):.1f} cm, yaw med {np.median(y):.1f} p90 "
          f"{np.percentile(y, 90):.1f} deg | valid {np.mean(tot['valid']):.2f} | action agree "
          f"{np.mean(tot['agree']):.2f} | veto rate {tot['veto'] / max(1, tot['home_steps']):.2f} | done "
          f"{len(tot['done'])}/{len(tot['h0'])}, true dist med "
          f"{100 * np.median(tot['done']) if tot['done'] else float('nan'):.1f} cm")


if __name__ == "__main__":
    main()
