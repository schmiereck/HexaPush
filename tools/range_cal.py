"""Encoder range vs overhead ground truth on live_fsm episodes (2026-12-11, for NetResearch's range/any-can head).

Every 2nd frame of every episode with overhead GT and the given encoder: each object the encoder reports (vis > 0.5)
whose bearing agrees with the GT within 20 deg is paired with its GT distance; the table prints the encoder's distance
quantiles per 0.1 m GT bin, cans and goals apart.

    python tools/range_cal.py [--encoder v14] [--glob "data/episodes/live_fsm/*.npz"] [--netresearch ../NetResearch]
Needs the NetResearch package (netresearch.hexa_code.Reader).
"""
import argparse
import glob
import math
import sys

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="v14")
    ap.add_argument("--glob", default="data/episodes/live_fsm/*.npz")
    ap.add_argument("--netresearch", default="../NetResearch")
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, a.netresearch)
    from netresearch.hexa_code import Reader

    r, rows = None, []
    for f in sorted(glob.glob(a.glob)):
        z = np.load(f)
        if "gt_robot_xy_yaw" not in z.files or str(z["encoder"]) != a.encoder:
            continue
        r = r or Reader(a.encoder)
        P = z["gt_robot_xy_yaw"]          # yaw in radians
        for i in range(0, len(P), a.stride):
            x, y, yaw = P[i]
            if np.isnan(x):
                continue
            pos, vis = r.percept({"fovea_rgb": z["fovea_rgb"][i], "periph_rgb": z["periph_rgb"][i],
                                  "head_pan_deg": float(z["head_pan_deg"][i]), "head_tilt_deg": float(z["head_tilt_deg"][i])})
            G = z["gt_goals_xy"][i] if z["gt_goals_xy"].ndim == 3 else z["gt_goals_xy"]
            W = np.concatenate([z["gt_cans_xy"][i], G])
            for k in range(6):
                if vis[k] <= 0.5 or np.isnan(W[k]).any():
                    continue
                dx, dy = W[k] - [x, y]
                rx, ry = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
                rows.append((k, math.hypot(rx, ry), math.hypot(*pos[k]), math.degrees(math.atan2(ry, rx)),
                             math.degrees(math.atan2(pos[k][1], pos[k][0]))))
    A = np.array(rows)
    for name, sel in (("cans", A[:, 0] < 4), ("goals", A[:, 0] >= 4)):
        B = A[sel & (np.abs(((A[:, 3] - A[:, 4]) + 180) % 360 - 180) < 20)]
        print(name, "n", len(B))
        for lo in np.arange(0.1, 1.5, 0.1):
            m = (B[:, 1] >= lo) & (B[:, 1] < lo + 0.1)
            if m.sum() < 5:
                continue
            q = np.percentile(B[m, 2], [10, 50, 90])
            print(f"  GT {lo:.1f}-{lo + 0.1:.1f} m: n {m.sum():4d}  encoder p10 {q[0]:.2f}  median {q[1]:.2f}  p90 {q[2]:.2f}")


if __name__ == "__main__":
    main()
