"""Empirically measure real RaspClaws gait kinematics, step-to-step wobble/pendulum, and head-pan response
from recorded overhead_v1 episodes (strictly separating train < TEST_FROM_STAMP from held-out test).

Used to calibrate the realistic simulation spec `sim_s1_v7` in `sim/hexapush_sim.py` without touching
`sim_s1_v4`, `sim_s1_v5`, or `sim_s1_v6`.

Usage:
    C:\\Users\\thomas\\Projekte\\NetResearch\\.venv\\Scripts\\python.exe tools/measure_real_kinematics.py
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
TEST_FROM_STAMP = 1797438600       # vh12 onwards: held out (SPEC v0.3 §7.5)
RECENT_TRAIN_FROM = 1797200000     # ~Dec 14+ after servo/setup stabilization, still strictly < TEST_FROM_STAMP
ACTION_NAMES = {
    0: "STOP",
    1: "FORWARD",
    2: "BACKWARD",
    3: "TURN_LEFT",
    4: "TURN_RIGHT",
    5: "ARC_LEFT",
    6: "ARC_RIGHT",
}


def stamp_of(path: str | Path) -> int:
    try:
        return int(Path(path).stem.split("_")[-1])
    except ValueError:
        return 0


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def robust_sd(x: np.ndarray) -> float:
    if len(x) < 4:
        return float("nan")
    q25, q75 = np.percentile(x, [25, 75])
    return float((q75 - q25) / 1.3489795)


def collect_steps(files: list[str], dt_max_ms: float = 60.0) -> dict:
    per_act: dict[int, list[tuple[float, float, float]]] = {a: [] for a in range(7)}
    per_act_ep: dict[int, list[tuple[float, float, float]]] = {a: [] for a in range(7)}
    consec_pairs: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {
        a: [] for a in range(1, 7)
    }
    pan_samples: list[tuple[float, float, int]] = []  # (cmd_pan, actual_pan, prev_act)
    n_eps = 0

    for fp in files:
        z = np.load(fp, allow_pickle=False)
        if "gt_robot_xy_yaw" not in z.files or "gt_valid" not in z.files:
            continue
        n_eps += 1
        g = np.asarray(z["gt_robot_xy_yaw"], float)
        ok = np.asarray(z["gt_valid"], bool) & np.all(np.isfinite(g), axis=-1)
        if "gt_dt_ms" in z.files:
            ok &= np.abs(np.nan_to_num(z["gt_dt_ms"], nan=1e9)) <= dt_max_ms
        act = np.asarray(z["action_id"], int)
        n = len(act)
        cyc = np.asarray(z["amount_cycles"], float) if "amount_cycles" in z.files else np.ones(n)
        cmd_pan = np.asarray(z["head_pan_deg"], float) if "head_pan_deg" in z.files else np.zeros(n)
        gt_head = np.asarray(z["gt_head_pan_tilt_deg"], float) if "gt_head_pan_tilt_deg" in z.files else None

        if gt_head is not None:
            for t in range(n):
                if ok[t] and np.isfinite(gt_head[t, 0]):
                    pa = int(act[t - 1]) if t > 0 else 0
                    pan_samples.append((float(cmd_pan[t]), float(gt_head[t, 0]), pa))

        ep_act: dict[int, list[tuple[float, float, float]]] = {a: [] for a in range(7)}
        prev_step: tuple[int, int, tuple[float, float, float]] | None = None
        for t in range(n - 1):
            a = int(act[t])
            if a not in per_act:
                prev_step = None
                continue
            if not (ok[t] and ok[t + 1]):
                prev_step = None
                continue
            if a != 0 and abs(float(cyc[t]) - 1.0) > 1e-3:
                prev_step = None
                continue
            # Exclude steps right against the rails where contact clips motion
            if abs(g[t, 0]) > 0.60 or abs(g[t, 1]) > 0.28:
                prev_step = None
                continue
            dx_w = g[t + 1, 0] - g[t, 0]
            dy_w = g[t + 1, 1] - g[t, 1]
            c, s = math.cos(g[t, 2]), math.sin(g[t, 2])
            fwd = c * dx_w + s * dy_w
            left = -s * dx_w + c * dy_w
            dyaw = math.degrees(wrap(g[t + 1, 2] - g[t, 2]))
            # Filter extreme ArUco jump outliers (>12 cm or >45 deg in 1 cycle)
            if abs(fwd) > 0.12 or abs(left) > 0.10 or abs(dyaw) > 45.0:
                prev_step = None
                continue
            rec = (fwd, left, dyaw)
            per_act[a].append(rec)
            ep_act[a].append(rec)
            if a in consec_pairs and prev_step is not None and prev_step[0] == a and prev_step[1] == t - 1:
                consec_pairs[a].append((prev_step[2], rec))
            prev_step = (a, t, rec)

        for a, rows in ep_act.items():
            if len(rows) >= 4:
                arr = np.asarray(rows)
                per_act_ep[a].append(tuple(np.median(arr, axis=0).tolist()))

    summary = {"n_episodes": n_eps, "actions": {}, "head_pan": {}}
    for a in range(7):
        arr = np.asarray(per_act[a], float)
        if len(arr) < 10:
            continue
        med = np.median(arr, axis=0)
        mean = np.mean(arr, axis=0)
        rsd = [robust_sd(arr[:, i]) for i in range(3)]
        p10 = np.percentile(arr, 10, axis=0)
        p90 = np.percentile(arr, 90, axis=0)
        ep_arr = np.asarray(per_act_ep[a], float)
        ep_sd = [robust_sd(ep_arr[:, i]) for i in range(3)] if len(ep_arr) >= 6 else [float("nan")] * 3
        lag1 = [float("nan")] * 3
        if a in consec_pairs and len(consec_pairs[a]) >= 20:
            p0 = np.asarray([u for u, _ in consec_pairs[a]], float)
            p1 = np.asarray([v for _, v in consec_pairs[a]], float)
            for i in range(3):
                if np.std(p0[:, i]) > 1e-6 and np.std(p1[:, i]) > 1e-6:
                    lag1[i] = float(np.corrcoef(p0[:, i], p1[:, i])[0, 1])
        summary["actions"][ACTION_NAMES[a]] = {
            "action_id": a,
            "n_steps": int(len(arr)),
            "n_episodes_4plus": int(len(ep_arr)),
            "median_fwd_left_yaw": [round(float(x), 4) for x in med],
            "mean_fwd_left_yaw": [round(float(x), 4) for x in mean],
            "robust_sd_fwd_left_yaw": [round(float(x), 4) for x in rsd],
            "p10_fwd_left_yaw": [round(float(x), 4) for x in p10],
            "p90_fwd_left_yaw": [round(float(x), 4) for x in p90],
            "between_ep_sd_fwd_left_yaw": [round(float(x), 4) for x in ep_sd],
            "lag1_corr_fwd_left_yaw": [round(float(x), 3) for x in lag1],
        }

    if pan_samples:
        arr = np.asarray(pan_samples, float)
        cmd, act_p, prev_a = arr[:, 0], arr[:, 1], arr[:, 2]
        by_bin = {}
        for b in (-45, -30, -15, 0, 15, 30, 45):
            m = np.abs(cmd - b) < 2.0
            if np.sum(m) >= 5:
                by_bin[str(b)] = {
                    "n": int(np.sum(m)),
                    "median_deg": round(float(np.median(act_p[m])), 2),
                    "robust_sd_deg": round(robust_sd(act_p[m]), 2),
                }
        # Linear fit on binned medians or all non-zero + zero samples weighted evenly per bin
        xs = np.array([float(k) for k in by_bin])
        ys = np.array([by_bin[k]["median_deg"] for k in by_bin])
        gain, offset = (np.polyfit(xs, ys, 1) if len(xs) >= 2 else (0.6, 0.0))
        # Wobble at pan=0 right after locomotion vs STOP
        m_stop = (np.abs(cmd) < 1.0) & (prev_a == 0)
        m_loco = (np.abs(cmd) < 1.0) & (prev_a >= 1) & (prev_a <= 6)
        summary["head_pan"] = {
            "n_samples": int(len(arr)),
            "linear_gain": round(float(gain), 4),
            "linear_offset_deg": round(float(offset), 2),
            "bins": by_bin,
            "pan0_sd_after_stop_deg": round(robust_sd(act_p[m_stop]), 2) if np.sum(m_stop) >= 10 else None,
            "pan0_sd_after_loco_deg": round(robust_sd(act_p[m_loco]), 2) if np.sum(m_loco) >= 10 else None,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-dir", default=str(HEXAPUSH_ROOT / "data" / "episodes" / "live_fsm"))
    ap.add_argument("--scan-dir", default=str(HEXAPUSH_ROOT / "data" / "episodes" / "live_scan"))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    all_fsm = sorted(glob.glob(str(Path(args.episodes_dir) / "*.npz")))
    train_all = [f for f in all_fsm if stamp_of(f) < TEST_FROM_STAMP]
    train_recent = [f for f in train_all if stamp_of(f) >= RECENT_TRAIN_FROM]
    test_fsm = [f for f in all_fsm if stamp_of(f) >= TEST_FROM_STAMP]

    all_scans = sorted(glob.glob(str(Path(args.scan_dir) / "*ps*.npz")))
    if not all_scans:
        all_scans = sorted(glob.glob(str(Path(args.scan_dir) / "*.npz")))

    report = {
        "train_all": collect_steps(train_all),
        "train_recent": collect_steps(train_recent),
        "test_heldout": collect_steps(test_fsm),
        "pan_scans": collect_steps(all_scans)["head_pan"],
    }

    for key in ("train_all", "train_recent", "test_heldout"):
        r = report[key]
        print(f"\n=== {key} ({r['n_episodes']} eps) ===")
        for name, d in r["actions"].items():
            m = d["median_fwd_left_yaw"]
            sd = d["robust_sd_fwd_left_yaw"]
            esd = d["between_ep_sd_fwd_left_yaw"]
            l1 = d["lag1_corr_fwd_left_yaw"]
            print(
                f"  {name:10s} n={d['n_steps']:5d} | med=({m[0]:+.4f}m, {m[1]:+.4f}m, {m[2]:+6.2f}°) "
                f"| step_sd=({sd[0]:.4f}, {sd[1]:.4f}, {sd[2]:5.2f}°) "
                f"| ep_sd=({esd[0]:.4f}, {esd[1]:.4f}, {esd[2]:4.2f}°) "
                f"| lag1=({l1[0]:+.2f}, {l1[1]:+.2f}, {l1[2]:+.2f})"
            )
        hp = r["head_pan"]
        if hp:
            print(
                f"  HEAD_PAN   gain={hp['linear_gain']} offset={hp['linear_offset_deg']}° "
                f"pan0_sd(stop/loco)={hp['pan0_sd_after_stop_deg']}/{hp['pan0_sd_after_loco_deg']}°"
            )
            for b, v in hp["bins"].items():
                print(f"    cmd={b:>4s}° -> med={v['median_deg']:+6.2f}° sd={v['robust_sd_deg']:4.2f}° (n={v['n']})")

    print("\n=== pan_scans (ps1..ps3) ===")
    print(json.dumps(report["pan_scans"], indent=2))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
