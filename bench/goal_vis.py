"""Does the pose get better in driving when goal sightings count only from a higher confidence on? (ProveNet wiki/20 13.9)

    python -m bench.goal_vis run --thr 0.5 --out a.jsonl [--procs 8] [--limit 2]      # as today
    python -m bench.goal_vis run --thr 0.9 --out b.jsonl
    python -m bench.goal_vis judge --old a.jsonl --new b.jsonl

Only the filter (GyroPose) is affected; everything else still counts a goal as seen from 0.5 on. Today's net (ppo_e6_s0) decides, robot_v4, with gyro;
the free targets with o2m_p1_s3 (--sets free) are only reported.
Scenes nobody has used: goal 120, rail 48, free 120. FIXED BEFORE THE RUN, all three have to be passed:
    P  the robot's own position (median error of a run) is better in more scenes than worse, sign test p < 0.05
    S  tasks solved, all sets together: not fewer than today
    G  normal goal scenes: at most 5 points worse
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench import accept_obs_v2 as A

SETS = {"goal": 120, "rail": 48, "free": 120}
GOAL_SEEDS, RAIL_SEED, TASK_SEED = (51, 52), 57, 20261229        # acceptance: 41 to 44, 47, 20261228; gate 11 to 29; training from 100 on


def _start(net: str, netresearch: str, thr: float) -> None:
    A.GOAL_SEEDS, A.RAIL_SEED, A.TASK_SEED = GOAL_SEEDS, RAIL_SEED, TASK_SEED
    A._start(A.PROFILE, "gyro", net, netresearch)
    from robot.planner.gyro_pose import GyroPose
    observe = GyroPose.observe

    def _observe(self, pos, vis, pan=0.0, tilt=0.0):
        errors.append(float(np.hypot(*(self.pose[:2] - _observe.sim.robot_pose()[:2]))) if _observe.sim is not None else np.nan)
        if vis is None:
            return observe(self, pos, vis, pan, tilt)
        v, fixes = np.array(vis, float), self.fixes
        weak = (np.arange(6) >= 4) & (v <= thr)
        observe(self, pos, np.where(weak, 0.0, v), pan, tilt)
        if self.fixes == fixes and abs(float(pan)) < self.pan_max and (v[4:6] > self.vis_min).any():
            self.fixes += 1                                          # who asks when a goal was last seen gets the same answer as today
    errors: list[float] = []
    _observe.sim, _observe.errors = None, errors
    GyroPose.observe = _observe
    act = A.B._Stack.act

    def _act(self, pos, vis, obs):
        _observe.sim = self.sim
        return act(self, pos, vis, obs)
    A.B._Stack.act = _act


def _work(job):
    if A.B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + A.B._W["init_error"])
    from robot.planner.gyro_pose import GyroPose
    GyroPose.observe.errors.clear()
    r = A.run_task((*job, A.PROFILE, "gyro"))
    e = 100 * np.array(GyroPose.observe.errors[1:])
    return {**r, "pose_med_cm": round(float(np.median(e)), 2), "pose_over8": round(float((e > 8).mean()), 3)}


def load(path: str) -> dict:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    return {(r["set"], r["i"]): r for r in rows}


def compare(old: dict, new: dict, sets) -> tuple:
    """Prints one line per set. -> goal scenes good enough, scenes with better / worse position and solved old / new of the last set."""
    goal = None
    for s in sets:
        k = [x for x in sorted(old) if s in (x[0], "all")]
        w, l = (sum(a[x]["solved"] and not b[x]["solved"] for x in k) for a, b in ((new, old), (old, new)))
        n = [sum(d[x]["solved"] for x in k) for d in (old, new)]
        down = [np.array([d[x]["down"]["pose_cm"] for x in k if d[x]["down"]]) for d in (old, new)]
        pw = sum(new[x]["pose_med_cm"] < old[x]["pose_med_cm"] for x in k)
        pl = sum(new[x]["pose_med_cm"] > old[x]["pose_med_cm"] for x in k)
        print(f"{s:5} n {len(k)} solved {n[0]} -> {n[1]} (+{w} -{l}, p {A.sign_p(w, l):.4f}) | set down wrongly "
              f"{' -> '.join(str(sum(d[x]['wrong_set_down'] for x in k)) for d in (old, new))} | position, median of the runs "
              f"{' -> '.join(f'{np.median([d[x]["pose_med_cm"] for x in k]):.1f}' for d in (old, new))} cm, better {pw} worse {pl}, p {A.sign_p(pw, pl):.4f}"
              f" | at set-down over 8 cm {' -> '.join(f'{100 * (v > 8).mean():.0f}' for v in down)} %")
        if s == "goal":
            goal = 100 * (n[1] - n[0]) / len(k) >= -A.WORSE_PP
    return goal, (pw, pl), n


def judge(old: dict, new: dict) -> bool:
    if set(old) == set(new) == {("free", i) for i in range(SETS["free"])}:
        compare(old, new, ("free",))
        print("free targets only: reported, no judgement")
        return False
    if set(old) != set(new) or len(old) != sum(SETS.values()) or len({r["code"] for d in (old, new) for r in d.values()}) != 1:
        print("NOT COMPLETE or different states of the code, no judgement")
        return False
    goal, (pw, pl), n = compare(old, new, (*SETS, "all"))
    ok = {"P position better": pw > pl and A.sign_p(pw, pl) < 0.05, "S solved not fewer": n[1] >= n[0], "G goal at most 5 points worse": goal}
    for name, v in ok.items():
        print("passed" if v else "FAILED", name)
    print("ACCEPTED" if all(ok.values()) else "NOT ACCEPTED")
    return all(ok.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--thr", type=float, required=True)
    r.add_argument("--net", required=True)
    r.add_argument("--netresearch", default=str(A.B.HEXAPUSH.parent / "NetResearch"))
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--sets", default="goal,rail,free")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--old", required=True)
    j.add_argument("--new", required=True)
    a = ap.parse_args()
    if a.cmd == "judge":
        judge(load(a.old), load(a.new))
        return
    key, out = dict(net=Path(a.net).stem, thr=a.thr, code=A.code()), Path(a.out)
    there = load(a.out) if out.exists() else {}
    if any({k: r.get(k) for k in key} != key for r in there.values()):
        ap.error(f"{out} belongs to another net, threshold or state of the code")
    jobs = [(s, i) for s in a.sets.split(",") for i in range(min(SETS[s], a.limit or SETS[s])) if (s, i) not in there]
    print(key, len(there), "there,", len(jobs), "to do", flush=True)
    with Pool(a.procs, _start, (a.net, a.netresearch, a.thr)) as p, out.open("a", encoding="utf-8") as f:
        for r in p.imap_unordered(_work, jobs):
            f.write(json.dumps({**key, **r}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
