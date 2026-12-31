"""Acceptance of a longer way back after setting a can down (ProveNet wiki/20 13.50, 13.51).

One can is brought to a goal (group a; b: the same without gyro) or set down somewhere on the way (group c), then the robot goes for a
second can. Counted: does the first can stay where it was set down, is RELEASE refused, does the robot walk into something behind it.

    python bench/accept_release.py run --steps 5 --group a --part 0/7 --out DIR      (PYTHONPATH decides whose code drives)
    python bench/accept_release.py compare OLD_DIR NEW_DIR
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys

GROUPS = {"a": (240, 1.0, 0), "b": (120, 0.0, 1), "c": (160, 1.0, 2)}         # drives, share of drives with gyro, seed block
SCENES, SEED = 614, 1_614_000_000
AT_GOAL, WIDE = 0.105, 0.14
PUSHED_M = 0.01


def beside(e: int, xy) -> float:
    """Distance (m) of the first can from the goal's middle along the board; 9: not at the goal."""
    right = (e // 4) % 2 == 1
    return abs(xy[1]) if abs(xy[0]) > 0.60 and (xy[0] > 0) == right else 9.0


def run(group: str, steps: int, part: int, parts: int, out: str, scenes: int, limit: int | None) -> None:
    import numpy as np

    from bench.llm_dry import bring, goal
    from bench.llm_sim import NOISE
    from bench.sim_obstacle import make_scene
    from robot.language.geometry import ROBOT_R, TABLE_X, TABLE_Y
    from robot.language.world import CAN_COLORS
    from robot.planner.contracts import BACKWARD
    from robot.planner.rl_push import load_rl_checkpoint
    from robot.profile import live_defaults
    from sim.rl_push_env_v2 import RLPushEnvV2

    n, gyro, block = GROUPS[group]
    net, _ = load_rl_checkpoint(live_defaults("robot_v5")["rl_weights"])
    env = RLPushEnvV2(NOISE, net=net, tasks="deliver", profile="robot_v5", carrying_scale=None, gyro_p=gyro, lying_p=0.0, lost_alarm=None)
    with open(f"{out}/{group}{part}.jsonl", "w", encoding="utf-8") as f:
        for e in range(part, limit or n, parts):
            k, other, g = e % 4, (e % 4 + 1 + e // 8 % 3) % 4, "AB"[(e // 4) % 2]
            sc = make_scene("full_trip", scenes + block, 2 * e)
            env.reset(SEED + (scenes - SCENES) * 1_000_000 + block * 10_000 + e, scene=dict(task=0, robot=[0.0, 0.0, 0.0], cans=sc["cans"]), slip=True)
            s = env.stack
            s.release_steps = steps
            cut = int(np.random.default_rng([scenes, e]).integers(2, 21)) if group == "c" else 0
            then = [bring(CAN_COLORS[other], goal("BA"["AB".index(g)]))[0]]
            s.commands[:] = [*bring(CAN_COLORS[k], goal(g)), *then]
            s.finished = False
            s._point_tc()
            d, carried, rail, pushed, back, before = dict(e=e, group=group, reached=False), 0, 0, 0.0, 0, None
            for t in range(420):
                if cut and before is None and s.order is not None and s.order.action == "TRANSPORT":
                    carried += 1
                    if carried == cut:
                        s.stop()
                        s.follow_up(["<RELEASE _ _ _>", *then], "llm")
                a = env._frame()
                text = s.commands[s.i] if s.i < len(s.commands) else ""
                inside = text.startswith("<RELEASE") and not s.asks
                if before is None and text.startswith("<RELEASE"):
                    before = env.cans.copy()
                    d.update(reached=True, t=t, pose=[round(float(v), 3) for v in env.pose], start=[round(float(v), 3) for v in before[k]], held=bool(env.held[k]))
                if before is not None and "done" not in d and not text.startswith("<RELEASE"):
                    d.update(done=t, set_down=[round(float(v), 3) for v in env.cans[k]], in_mouth=bool(env.held[k]))
                if s.asks:
                    break
                cans, blocked = env.cans.copy(), env.blocked
                env._move(a)
                if inside and a == BACKWARD:
                    if env.blocked == blocked:
                        back += 1
                        x, y, th = env.pose                     # the robot's tail beyond the edge of the table: against the rail
                        rail += int(abs(x - ROBOT_R * math.cos(th)) > TABLE_X or abs(y - ROBOT_R * math.sin(th)) > TABLE_Y)
                    pushed = max(pushed, max(math.dist(cans[j], env.cans[j]) for j in range(4) if j != k))
            d.update(failed=s.failed, i=s.i, back=back, rail=rail, pushed=round(float(pushed), 3), end=[round(float(v), 3) for v in env.cans[k]], steps=t)
            f.write(json.dumps(d) + "\n")
            f.flush()
    env.close()


def summary(rows: list[dict]) -> dict:
    at = [d for d in rows if d["reached"]]
    done = [d for d in at if "done" in d]
    goals = [d for d in done if beside(d["e"], d["set_down"]) <= WIDE]
    return {"drives": len(rows), "came to RELEASE": len(at), "RELEASE failed": len(at) - len(done),
            "in the mouth after it": sum(d["in_mouth"] for d in done),
            "moved > 3 cm afterwards": sum(math.dist(d["set_down"], d["end"]) > 0.03 for d in done),
            "moved > 10 cm afterwards": sum(math.dist(d["set_down"], d["end"]) > 0.10 for d in done),
            "at the goal (14 cm) when set down": len(goals),
            "at the goal (14 cm) in the end": sum(beside(d["e"], d["end"]) <= WIDE for d in at),
            "at the goal (10.5 cm) in the end": sum(beside(d["e"], d["end"]) <= AT_GOAL for d in at),
            "pulled away from the goal": sum(beside(d["e"], d["end"]) > WIDE for d in goals),
            "walked against the rail behind": sum(d["rail"] > 0 for d in at),
            "pushed another can while walking back": sum(d["pushed"] > PUSHED_M for d in at),
            "second GRAB failed": sum(bool(d["failed"]) for d in done)}


def read(folder: str, group: str) -> list[dict]:
    return sorted((json.loads(x) for p in glob.glob(f"{folder}/{group}*.jsonl") for x in open(p, encoding="utf-8")), key=lambda d: d["e"])


def compare(old: str, new: str) -> None:
    for g in GROUPS:
        a, b = summary(read(old, g)), summary(read(new, g))
        print(f"\ngroup {g}" + " " * 36 + "old   new")
        for key in a:
            print(f"  {key:40}{a[key]:5}{b[key]:6}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--steps", type=int, required=True)
    r.add_argument("--group", choices=GROUPS, required=True)
    r.add_argument("--part", default="0/1")
    r.add_argument("--out", required=True)
    r.add_argument("--scenes", type=int, default=SCENES, help="another number for trying out")
    r.add_argument("--limit", type=int)
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    a = ap.parse_args(argv)
    if a.what == "compare":
        compare(a.old, a.new)
    else:
        run(a.group, a.steps, *map(int, a.part.split("/")), a.out, a.scenes, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
