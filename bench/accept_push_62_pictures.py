"""Acceptance of the push net of step 6.2 in the picture simulator, against the robot of today (rules: ProveNet wiki/20 14.10, fixed before the training).

    python -m bench.accept_push_62_pictures run --net today   --pose gyro --out old_gyro.jsonl          # both again with --pose vo
    python -m bench.accept_push_62_pictures run --net new.npz --pose gyro --out new_gyro.jsonl          # new.npz: with t2_r2 for marked cans
    python -m bench.accept_push_62_pictures judge --new new_gyro.jsonl new_vo.jsonl --old old_gyro.jsonl old_vo.jsonl

robot_v5, only the push net differs. New scenes, none of them ever used: do NOT choose a net on them, and only ONE net is judged on them.
    goal   300  target can to an empty goal board            point  200  to a free place (corner, rail, field, beside or between cans)
    rail   100  the same, the can lies at a rail             hidden 100  another can hides the target can from the start
    second 150  another can stands at the goal already       mark   200  a marked can 4 to 10 cm beside the straight way to a goal board
Every second scene with another gait: steps and turns 0.75 to 1.10 of the measured ones, -2 to +2 deg turn per step ahead. Without a gyro
the first half of every set.
Delivered: no FAILED before the can is set down, and at that moment it stands at the place, 10.5 cm beside the middle of a goal board. second: 14 cm,
and the can that was there is still at the goal at the end.
With a gyro: 1  goal, rail and second together: at most 3 points less often delivered     2  each set without a mark: at most 10 points less often
             3  all sets without a mark together: more often, p < 0.05                    4  mark: delivered, and delivered with the marked can moved at most 5 cm, each at most 5 points less often
Without:     5  all sets without a mark together: at most 5 points less often
Each net drives all its scenes on the same computer as the net it is compared with. --pilot: other scenes, to try the program.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import numpy as np

from bench import accept_obs_v2 as A
from robot.language.geometry import CAN_R
from robot.language.resolver import goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState

SETS = {"goal": 300, "rail": 100, "second": 150, "point": 200, "hidden": 100, "mark": 200}
PLAIN, BOARD = ("goal", "rail", "second", "point", "hidden"), ("goal", "rail", "second")
SEED, PILOT = 20270110, 20270109
POSES, PROFILE = ("gyro", "vo"), "robot_v5"
GAIT, GAIT_YAW, AT_GOAL_M = (0.75, 1.10), (-2.0, 2.0), 0.14
TOGETHER_PP, EACH_PP, MARK_PP, VO_PP, P_MORE, SPARED_CM = 3.0, 10.0, 5.0, 5.0, 0.05, 5.0


# -- the tasks ------------------------------------------------------------------------------------------------------------
def task(name: str, i: int, seed: int = SEED) -> dict:
    from sim import rl_push_env_v2 as V
    kind, want = ("avoid", "<TRANSPORT _ <in_front_of near _ <goal _ ") if name == "mark" else (name, "")
    keep = V.TRAIN_SCENES, V.AVOID_P
    V.TRAIN_SCENES, V.AVOID_P = A.BASE_SCENES, 0.0                          # make_task of the training, on scenes it never sees
    try:
        for n in range(100):
            sc, commands, _ = V.make_task(kind, np.random.default_rng([seed, list(SETS).index(name), i, n]))
            if len(commands) == 2 and want in commands[1]:
                break
        else:
            raise RuntimeError(f"no task {name} {i}")
    finally:
        V.TRAIN_SCENES, V.AVOID_P = keep
    marked = None
    if name == "mark":
        marked = CAN_COLORS.index(commands[0][commands[0].rindex("<can "):].split()[1])
    return dict(set=name, i=i, scene=sc, commands=[*commands, "<RELEASE _ _ _>"], slip=bool(i // 8 % 2), marked=marked)


def gait(name: str, i: int, seed: int = SEED) -> tuple[float, float]:
    """Factor on steps and turns, turn per step ahead (deg). Even scenes: as measured."""
    from sim.hexapush_sim import MOTION_LIVE
    r = np.random.default_rng([seed, 99, list(SETS).index(name), i])
    return (float(r.uniform(*GAIT)), float(r.uniform(*GAIT_YAW))) if i % 2 else (1.0, MOTION_LIVE[1][2])


def at_board(goal, xy) -> bool:
    """At the goal board, at most 14 cm beside its middle."""
    y0 = float(goal.anchor.xy[1])
    return bool(abs(xy[1] - y0) <= AT_GOAL_M and goal_margin(goal, (float(xy[0]), y0), CAN_R, WorldState((0.0, 0.0, 0.0), {})) >= 0)


def prepare(t: dict, seed: int = SEED):
    def start(sim, stack):
        from sim.hexapush_sim import MOTION_LIVE, MOTION_V7
        factor, yaw = gait(t["set"], t["i"], seed)
        m = {**MOTION_V7, **MOTION_LIVE}
        m[1] = (*m[1][:2], yaw)
        sim.cfg = replace(sim.cfg, motion={a: tuple(factor * v for v in x) for a, x in m.items()})
        sc, tc, seen, see = t["scene"], t["scene"]["task"] // 2, [False], stack.observe

        def observe(*a, **k):
            out = see(*a, **k)
            seen[0] = seen[0] or bool(stack.pf.cans_known()[tc])
            return out
        stack.observe = observe
        second, goal = sc.get("second"), None
        if second is not None:
            w = WorldState(tuple(sc["robot"]), {k: tuple(v) for k, v in sc["cans"].items()}, carried=tc)
            goal = resolve(t["commands"][1], w, "planner").goal

        def finish() -> dict:
            there = None if second is None else at_board(goal, sim.cans_xyz()[second, :2])
            return dict(gait=round(factor, 3), gait_yaw=round(yaw, 2), on_map=seen[0], first_there=there)
        return finish
    return start


def _work(job):
    if A.B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + A.B._W["init_error"])
    name, i = job[:2]
    seed = PILOT if name.startswith("pilot_") else SEED
    t = task(name.removeprefix("pilot_"), i, seed)
    return {**A.run_task(job, t, [seed, list(SETS).index(t["set"]), i], prepare=prepare(t, seed)), "set": name}


def names(pose: str, pilot: int = 0) -> list[tuple[str, int]]:
    if pilot:
        return [("pilot_" + s, i) for s in SETS for i in range(pilot)]
    return [(s, i) for s, n in SETS.items() for i in range(n if pose == "gyro" else n // 2)]


# -- the judgement --------------------------------------------------------------------------------------------------------
def at_14(r: dict) -> bool:
    return not r["help"] and bool(r["down"]) and bool(r["down"]["at_14"])


def delivered(r: dict) -> bool:
    return at_14(r) and bool(r["first_there"]) if r["set"].endswith("second") else bool(r["solved"])


def spared(r: dict) -> bool:
    return delivered(r) and r["marked_cm"] <= SPARED_CM


def _pool(d: dict, sets) -> dict:
    return {(s, i): r for s in sets for i, r in d[s].items()}


def judge(pose: str, new: dict, old: dict) -> dict:
    """new, old: {set: {i: row}} of one pose mode, complete. -> {rule: (passed, numbers)}"""
    out = {}

    def less(text, sets, allowed, good=delivered):
        q = A.paired(_pool(new, sets), _pool(old, sets), good)
        out[f"{text}: at most {allowed:g} points less often"] = 100 * (q["new"] - q["old"]) >= -allowed * q["n"], q
    if pose == "vo":
        less("5 all without a mark, delivered", PLAIN, VO_PP)
        return out
    less("1 goal, rail, second, delivered", BOARD, TOGETHER_PP)
    for s in PLAIN:
        less(f"2 {s}, delivered", (s,), EACH_PP)
    q = A.paired(_pool(new, PLAIN), _pool(old, PLAIN), delivered)
    out["3 all without a mark, delivered: more often, p < 0.05"] = q["new"] > q["old"] and q["p"] < P_MORE, q
    less("4 mark, delivered", ("mark",), MARK_PP)
    less("4 mark, delivered and marked can moved at most 5 cm", ("mark",), MARK_PP, spared)
    return out


def describe(rows: list[dict]) -> str:
    pct = lambda v: f"{100 * np.mean(v):.0f} %" if len(v) else "-"
    d = [r["down"] for r in rows if r["down"]]
    return (f"n {len(rows)}, delivered {pct([delivered(r) for r in rows])} (gait as measured {pct([delivered(r) for r in rows if r['gait'] == 1])}, other "
            f"{pct([delivered(r) for r in rows if r['gait'] != 1])}), up to 14 cm {pct([at_14(r) for r in rows])}, help {sum(r['help'] for r in rows)}, never on the map "
            f"{sum(not r['on_map'] for r in rows)}, wrong can grabbed {sum(r['wrong_capture'] for r in rows)}, another can moved over 5 cm "
            f"{pct([r['foreign_cm'] > 5 for r in rows])}, own pose at set-down {np.median([x['pose_cm'] for x in d]) if d else float('nan'):.1f} cm, steps {np.median([r['steps'] for r in rows]):.0f}")


def report(new_files, old_files) -> bool:
    new, old, passed = A.load(new_files), A.load(old_files), True
    if len({r["code"] for d in (new, old) for sets in d.values() for rows in sets.values() for r in rows.values()}) > 1:
        raise ValueError("the results come from different states of robot/, sim/ or profiles/")
    for pose in POSES:
        n, o = new.get((PROFILE, pose), {}), old.get((PROFILE, pose), {})
        want = {s: {i for x, i in names(pose) if x == s} for s in SETS}
        for s in SETS:
            for who, d in (("old", o), ("new", n)):
                if d.get(s):
                    print(f"{pose} {who} {s:7}{describe(list(d[s].values()))}")
        if any(set(d.get(s, ())) != k for d in (n, o) for s, k in want.items()):
            print(f"{pose}: NOT COMPLETE, no judgement")
            passed = False
            continue
        for rule, (ok, q) in judge(pose, n, o).items():
            passed &= ok
            print(f"{pose} {'passed' if ok else 'FAILED'}  {rule}: new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
        for what, sets, good in (("the same with at most 14 cm beside the middle", ("goal", "rail", "hidden"), at_14), ("other cans left alone", PLAIN, A.clean)):
            q = A.paired(_pool(n, sets), _pool(o, sets), good)
            print(f"{pose} (reported only)  {what}: new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
    print("ACCEPTED" if passed else "NOT ACCEPTED", "(also needed: under 0.5 ms per step, see run, and all tests green)")
    return passed


def main() -> None:
    from robot.profile import live_defaults
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--net", required=True, help=".npz with both nets, or today = the one of robot_v5")
    r.add_argument("--pose", choices=POSES, required=True)
    r.add_argument("--limit", type=int, default=0, help="only the first ones of each set: to run it in parts, no judgement")
    r.add_argument("--pilot", type=int, default=0, help="so many other scenes of each set, to try the program")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--netresearch", default=str(A.B.HEXAPUSH.parent / "NetResearch"))
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--new", nargs="+", required=True)
    j.add_argument("--old", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "judge":
        sys.exit(0 if report(a.new, a.old) else 1)
    a.profile = PROFILE
    a.net = live_defaults(PROFILE)["rl_weights"] if a.net == "today" else a.net
    A.drive(a, _work, names(a.pose, a.pilot), ap.error)


if __name__ == "__main__":
    main()
