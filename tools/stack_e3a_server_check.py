"""Offline check of live_fsm --home-stack --home-e3a {h1,b1}: the same policy_server calls as live, on recorded frames.

Per episode: hexa_e3a_reset(yaw0 by task parity, as live_fsm), then for each recorded frame hexa_percept + hexa_e3a_step
(prev = executed action before, 13 at the start; cycles = its recorded amount), RemotePose -> PlannerStack.observe;
in the home phase the stack also decides (not executed: the recorded motion stays). Reports the E3a pose error against
the overhead truth (gt_valid, |gt_dt_ms| <= 60) and the share of stack decisions that differ in class from the recorded.

    python tools/stack_e3a_server_check.py --e3a h1 --files "data/episodes/live_fsm/live_fsm_live_task*_17975*.npz"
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

from robot.live_fsm import _call, _send, connect_policy_server  # noqa: E402
from robot.planner.contracts import LOCOMOTION, CaptureState  # noqa: E402
from robot.planner.e3a_remote import RemotePose  # noqa: E402
from robot.planner.e3b_experts import SingleCanToGoal  # noqa: E402
from robot.planner.stack import PlannerStack  # noqa: E402
from robot.target_memory import with_range  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", required=True)
    ap.add_argument("--e3a", choices=["h1", "b1"], default="h1")
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--port", type=int, default=6091)
    a = ap.parse_args()
    conn, srv = connect_policy_server(a.port, True)
    _call(conn, {"op": "hexa_load", "encoder": a.encoder, "mem": None, "cip_encoder": None, "e3a": a.e3a})
    errs, dys = [], []
    try:
        for f in sorted(glob.glob(a.files)):
            z = np.load(f, allow_pickle=True)
            if "gt_robot_xy_yaw" not in z.files:
                continue
            task = int(z["task_id"][0])
            _call(conn, {"op": "hexa_e3a_reset", "yaw0": 0.0 if task % 2 == 0 else math.pi})
            rp = RemotePose()
            stk = PlannerStack(SingleCanToGoal(task), rp, fix_pan_max_deg=7.5)
            n, act, ph = len(z["action_id"]), z["action_id"], z["phase"]
            cyc = z["amount_cycles"] if "amount_cycles" in z.files else np.ones(n)
            gt = z["gt_robot_xy_yaw"]
            ok = z["gt_valid"].astype(bool) & (np.abs(z["gt_dt_ms"]) <= 60)
            e_ep, home_n = [], 0
            for t in range(n):
                arrs = {"fov": z["fovea_rgb"][t][None].astype(np.uint8), "per": z["periph_rgb"][t][None].astype(np.uint8),
                        "head": np.array([[z["head_pan_deg"][t], z["head_tilt_deg"][t]]], np.float32),
                        "task": np.array([task], np.int64)}
                pc = _call(conn, {"op": "hexa_percept"}, arrs)[1]
                pos = with_range(np.asarray(pc["pos"][0], float), np.asarray(pc["dist_cls"][0], np.float32))
                vis = np.asarray(pc["vis"][0], float)
                h, ar = _call(conn, {"op": "hexa_e3a_step"},
                              {"fov": arrs["fov"], "per": arrs["per"], "head": arrs["head"],
                               "prev": np.array([int(act[t - 1]) if t else 13], np.int64),
                               "cycles": np.array([float(cyc[t - 1]) if t else 1.0], np.float32)})
                rp.update(h, ar)
                stk.observe(pos, vis, float(z["head_pan_deg"][t]), float(z["head_tilt_deg"][t]))
                if ph[t] == "home":
                    if stk.expert.phase not in ("home", "home_face"):
                        stk.expert.phase = "home"
                    stk.decide(float(z["head_pan_deg"][t]), CaptureState())
                    home_n += 1
                    if ok[t]:
                        e_ep.append([rp.pose[0] - gt[t, 0], rp.pose[1] - gt[t, 1]])
                stk.executed(int(act[t]), float(cyc[t]) if int(act[t]) in LOCOMOTION else 0.0)
            if e_ep:
                e = np.array(e_ep)
                errs += list(np.hypot(e[:, 0], e[:, 1]))
                dys += list(e[:, 1])
                print(f"{os.path.basename(f)[14:-4]:24s} home {home_n:3d} | {a.e3a} err med "
                      f"{100 * np.median(np.hypot(e[:, 0], e[:, 1])):5.1f} cm dy {100 * e[:, 1].mean():+5.1f}", flush=True)
    finally:
        _send(conn, {"op": "quit"})
        conn.close()
        if srv is not None:
            srv.wait(timeout=30)
    if errs:
        print(f"\n{a.e3a}: home err med {100 * np.median(errs):.1f} p90 {100 * np.percentile(errs, 90):.1f} cm, "
              f"dy {100 * np.mean(dys):+.1f} cm")


if __name__ == "__main__":
    main()
