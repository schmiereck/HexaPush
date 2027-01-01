"""How well would the robot's own map of the cans have been with another encoder? Recorded live runs, the map built anew (ProveNet wiki/20 14.5).

Same pictures, same steps, same gyro and the same "can in the pusher" for every net; only what the encoder and its bearing head see
differs. Per step and can that the overhead camera sees and that is not in the pusher:
    well   on the map and at most 10 cm beside its place        wrong   on the map and more than 20 cm beside it
Share of steps per run, mean over the runs. The overhead camera only measures here.

    python tools/map_replay.py --nets v18c@1+b1@0 new@0+bnew@0*1.1 --runs 1798410783-1798413317"""
from __future__ import annotations

import argparse
import glob
import io
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "NetResearch")]
from robot.language.world import CAN_COLORS  # noqa: E402
from robot.planner.gyro_pose import GyroPose  # noqa: E402
from robot.target_memory import MOTION_TRAIN, with_range  # noqa: E402

WELL_M, WRONG_M = 0.10, 0.20
LESS_WELL, MORE_WRONG = 5.0, 3.0          # points another encoder may be worse (antigravity, 2027-01-01, before there was a candidate)
NEEDS = {"gt_cans_xy", "gt_cans_valid", "gt_valid", "gt_can_in_pusher", "stack_phase", "cmd_texts", "cmd_index", "learned_cip", "fovea_rgb"}
EPISODES, RAW, CACHE = (ROOT / "data" / d for d in ("episodes/live_fsm", "raw/live_fsm", "map_replay_cache"))


def number(f) -> int:
    return int(Path(f).stem[-10:])


def pictures(f: Path, n: int) -> list:
    """The camera picture of every step, from the raw pictures of the run."""
    from PIL import Image
    with np.load(RAW / f.name) as d:
        jpeg, off, step = d["jpeg"], d["offsets"], d["step"]
    at = {int(s): jpeg[off[i]:off[i + 1]] for i, s in enumerate(step)}
    if missing := [t for t in range(n) if t not in at]:
        raise ValueError(f"{f.name}: no raw picture for steps {missing[:5]}")
    return [np.asarray(Image.open(io.BytesIO(at[t].tobytes())).convert("RGB")) for t in range(n)]


def percepts(net: str, f: Path, z) -> dict:
    """pos [n, 6, 2] with the distance of the range head, vis [n, 6], bear [n, 6] deg (not there without a bearing head)."""
    kept = CACHE / f"{net}__{f.name}"
    if kept.exists():
        with np.load(kept) as d:
            return {k: d[k] for k in d.files}
    import torch
    from netresearch.hexa_code import Reader
    from netresearch.hexa_res import fovea
    torch.set_num_threads(1)
    enc, _, head = net.partition("+")
    rd, n = Reader(enc), len(z["action_id"])
    if head:
        rd.load_bearing(head, enc)
    fov = np.stack([fovea(x, 48, even=True) for x in pictures(f, n)]) if rd.even else z["fovea_rgb"][:n]
    look = np.stack([z["head_pan_deg"][:n], z["head_tilt_deg"][:n]], -1).astype(np.float32)
    P, V, R = rd.rng(fov, z["periph_rgb"][:n], look)
    out = dict(pos=np.stack([with_range(p, d) for p, d in zip(np.asarray(P, float), R["dist_cls"])]), vis=V)
    if head:
        out["bear"] = rd.bearing(fov, z["periph_rgb"][:n], look)[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(kept, **out)
    return out


def held(z, n: int) -> np.ndarray:
    """[n]: colour the robot took to be in its pusher, -1 = none. From its own commands and the pusher net of the run."""
    texts, out = [str(t) for t in z["cmd_texts"]], np.full(n, -1)
    for t in range(n):
        grabs = [m[1] for c in texts[:int(z["cmd_index"][t]) + 1] if (m := re.match(r"<GRAB <can ([a-z]+) ", c))]
        if grabs and z["learned_cip"][t] and str(z["stack_phase"][t]) in ("rl_push", "push", "release"):
            out[t] = CAN_COLORS.index(grabs[-1])
    return out


def turned(z, n: int) -> list[tuple]:
    """What the pose got as the turn in every step: the gyro, or the turn from the pictures and how far to trust it."""
    if "gyro_angle" in z.files and len(z["gyro_angle"]) >= n:
        return [(float(a),) if math.isfinite(a) else (None,) for a in z["gyro_angle"][:n]]
    from robot.picture_watch import TURN_SD_DEG
    out, angle = [], 0.0
    for t in range(n):
        ok = bool(z["cmd_watch_turn_valid"][t])
        a, c = int(z["action_id"][t - 1]) if t else 0, float(z["amount_cycles"][t - 1]) if t else 0.0
        angle += float(z["cmd_watch_turn_deg"][t]) if ok else MOTION_TRAIN[a][2] * c if a in range(1, 9) else 0.0
        out.append((angle, TURN_SD_DEG[ok]))
    return out


def replay(z, pc: dict, factor: float | None = None) -> dict:
    """factor: on the goal bearing while a can is carried, None = the one of the recorded run. -> pose [n, 3], cans [n, 4, 2] (nan: not on the map)"""
    n = len(z["action_id"])
    pan_max = 65.0 if z["stack_look_head"] else 7.5
    pf = GyroPose(pan_max=pan_max, yaw0=float(z["stack_pose_xy_yaw"][0][2]), rail_pose="cmd_rail_fixes" in z.files)
    still = z["cmd_standstill"].astype(bool) if "cmd_standstill" in z.files else np.zeros(n, bool)
    if factor is None:
        factor = float(z["cmd_goal_bearing_carrying"]) if "cmd_goal_bearing_carrying" in z.files else 1.0
    can_bearing = "cmd_can_bearing" in z.files and bool(np.ravel(z["cmd_can_bearing"])[0])
    hold, turn, poses, cans = held(z, n), turned(z, n), [], []
    for t in range(n):
        if t:
            a = int(z["action_id"][t - 1])
            walk = a in range(1, 9) and not still[t]
            pf.move(a if walk else 0, float(z["amount_cycles"][t - 1]) if walk else 0.0)
        if "bear" in pc:
            pf.bearing(pc["bear"][t, 4:6], pc["bear"][t, :4] if can_bearing else None)
        pf.gyro(*turn[t])
        pf.goal_factor = factor if str(z["stack_phase"][t]) in ("rl_push", "release") else 1.0
        if abs(float(z["head_pan_deg"][t])) < pan_max:
            pf.observe(pc["pos"][t], pc["vis"][t], float(z["head_pan_deg"][t]), float(z["head_tilt_deg"][t]))
        if hold[t] >= 0:
            pf.set_carried(int(hold[t]))
        poses.append(np.array(pf.pose, float))
        cans.append(np.where(pf.cans_known()[:, None], pf.cans_world(), np.nan))
    return dict(pose=np.array(poses), cans=np.array(cans))


def score(z, r: dict) -> dict:
    n = len(z["action_id"])
    true = z["gt_cans_xy"][:n].astype(float)
    seen = z["gt_valid"][:n].astype(bool)[:, None] & z["gt_cans_valid"][:n].astype(bool).reshape(n, -1) & np.isfinite(true).all(-1) & ~z["gt_can_in_pusher"][:n].astype(bool)
    off = np.linalg.norm(r["cans"] - true, axis=-1)                      # nan: not on the map, neither well nor wrong
    ok = z["gt_valid"][:n].astype(bool)
    return dict(n=int(seen.sum()), well=float((off[seen] <= WELL_M).mean()), wrong=float((off[seen] > WRONG_M).mean()),
                pose_cm=100 * float(np.linalg.norm(r["pose"][:, :2] - z["gt_robot_xy_yaw"][:n, :2], axis=-1)[ok].mean()),
                live_cm=100 * float(np.median(np.linalg.norm(r["pose"][:, :2] - z["stack_pose_xy_yaw"][:n, :2], axis=-1))))


def span(d, n: int = 20000) -> tuple[float, float]:
    """95 % range of the mean of d (one number per run), runs drawn anew."""
    d = np.asarray(d, float)
    m = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def one(job) -> tuple:
    net, f = job
    eyes, _, factor = net.partition("*")
    factor = float(factor) if factor else None if eyes.endswith("+b1@0") else 1.0      # the one of the run was measured for b1@0
    with np.load(f, allow_pickle=True) as z:
        if lacks := NEEDS - set(z.files):
            return net, number(f), f"without {', '.join(sorted(lacks))}"
        z_ = _Kept(z)
        return net, number(f), score(z_, replay(z_, percepts(eyes, Path(f), z_), factor))


class _Kept:
    """An npz whose arrays are read once; np.load reads and unpacks them anew at every z[k]."""
    def __init__(self, z):
        self.files, self._z, self._d = z.files, z, {}

    def __getitem__(self, k):
        if k not in self._d:
            self._d[k] = self._z[k]
        return self._d[k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nets", nargs="+", required=True, help="encoder, encoder+bearing head or encoder+bearing head*factor on the goal bearing while carrying; the first one is what the others are compared with")
    ap.add_argument("--runs", required=True, help="first-last, by the number at the end of the file name")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.runs.split("-"))
    files = sorted((f for f in glob.glob(str(EPISODES / "*.npz")) if lo <= number(f) <= hi and (RAW / Path(f).name).exists()), key=number)
    with Pool(a.procs) as p:
        got = p.map(one, [(net, f) for net in a.nets for f in files], chunksize=1)
    rows = {(net, e): r for net, e, r in got}
    runs = [number(f) for f in files if not isinstance(rows[a.nets[0], number(f)], str)]
    for f in files:
        if number(f) not in runs:
            print(f"left out {number(f)}: {rows[a.nets[0], number(f)]}")
    print(f"{len(runs)} runs; well / wrong in % of the steps, pose: mean error in cm, live: median distance to the pose of the run in cm")
    for e in runs:
        print(e, *(f"| {net} {100 * r['well']:.0f} / {100 * r['wrong']:.0f}, {r['pose_cm']:.1f}, {r['live_cm']:.1f}" for net in a.nets for r in [rows[net, e]]))
    mean = {net: [100 * float(np.mean([rows[net, e][k] for e in runs])) for k in ("well", "wrong")] for net in a.nets}
    for net, (well, wrong) in mean.items():
        d = (well - mean[a.nets[0]][0], wrong - mean[a.nets[0]][1])
        print(f"{net}: well {well:.1f} %, wrong {wrong:.1f} %" + ("" if net == a.nets[0] else f"; against {a.nets[0]} {d[0]:+.1f} and {d[1]:+.1f} points: {'holds' if d[0] >= -LESS_WELL and d[1] <= MORE_WRONG else 'does NOT hold'} (at most {LESS_WELL:.0f} less, {MORE_WRONG:.0f} more)"))
        if net != a.nets[0]:
            lo_hi = [span([100 * (rows[net, e][k] - rows[a.nets[0], e][k]) for e in runs]) for k in ("well", "wrong")]
            print("    95 % range over the runs: " + ", ".join(f"{k} {lo:+.1f} to {hi:+.1f}" for k, (lo, hi) in zip(("well", "wrong"), lo_hi)))


if __name__ == "__main__":
    main()
