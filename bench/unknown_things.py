"""Does robot_v5 run into things it does not know, and can its second push net drive around them? (ProveNet wiki/20 14.6, experiment)

    python -m bench.unknown_things run --out x.jsonl [--arms none,some:today,some:bridge,way:today,way:bridge] [--first 0 --n 120] [--pilot]
    python -m bench.unknown_things report x.jsonl

Picture simulator, target can to a goal board. The same scenes in every arm:
    none   only the four cans                       some   1 to 3 unknown things anywhere (can without a sticker, block, cup)
    way    one unknown thing 0 to 10 cm beside the straight way, before or after the grab
    today  robot_v5 as it is: it knows nothing of them
    bridge the open map (robot/planner/open_map.py) gives the unknown thing in the way to the second net of robot_v5 as if it were a marked
           can, with the same rules for when that net drives and when it gives up (robot/planner/avoid_net.py)
Nothing of this is on the robot. There is no detector: where the things are comes from the simulator with the assumed errors of
OracleError.some(), so the bridge shows what the second net could do, not what the robot would do.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bench import accept_obs_v2 as A
from robot.planner.avoid_net import HOLD, TwoNets, marked_close
from robot.planner.open_map import OpenMap
from robot.planner.rl_push import MAX_AGE_NORM

B = A.B
PROFILE = "robot_v5"
ARMS = ("none", "some:today", "some:bridge", "way:today", "way:bridge")
SEEDS, EACH, WORLD = (81, 82, 83, 84), 50, 20270106
PILOT = (31, 32, 33, 34)                            # scenes used up before
KNOWN_COS = 0.96                                    # looks like one of the four cans (at 0.9 every eighth unknown thing did)
OWN_M = 0.07                                        # so close to the target can it is the target can
BESIDE_M = 0.10
TOUCHED_CM, PUSHED_CM = 2.0, 5.0


# -- the bridge -----------------------------------------------------------------------------------------------------------
def can_looks() -> np.ndarray:
    from sim.frame_oracle import look_vector
    from sim.hexapush_sim import CAN_H, CAN_R, CAN_RGB
    return np.array([look_vector("can", c, CAN_R, CAN_H) for c in CAN_RGB])


class OpenNets(TwoNets):
    """robot_v5's two nets. The second one also gets the unknown thing that is in the way, as a fifth can with a mark."""

    def __init__(self, nets: TwoNets, stack, things: OpenMap, looks: np.ndarray):
        super().__init__(nets.base, nets.avoid, SimpleNamespace(order=None), nets.again_m)
        self.real, self.things, self.looks, self._seen_order = stack, things, looks, None
        self.ids: set[int] = set()                  # things the second net was shown

    def unknown(self) -> list:
        """Everything on the open map but the four cans."""
        s = self.real
        st, tc = s._now[0], s.rl.tc
        own = [st.cans_world_xy[tc]] if st.can_known[tc] else []
        if s.held is not None:
            x, y, yaw = st.pose_xy_yaw
            own.append((x + HOLD * math.cos(yaw), y + HOLD * math.sin(yaw)))
        return [t for t in self.things.things() if (self.looks @ t.z).max() < KNOWN_COS and all(math.dist(t.xy, p) > OWN_M for p in own)]

    def _view(self, thing=None) -> SimpleNamespace:
        """The stack as the rules of TwoNets see it, with thing as can number 4."""
        s = self.real
        (st, cs), v = s._now, self.stack
        if self._seen_order is not s.order:         # one view per command: TwoNets counts per command
            self._seen_order, o = s.order, s.order
            v.order = SimpleNamespace(action=o.action, avoid=tuple(o.avoid))
        v.order.avoid = tuple(s.order.avoid) + ((4,) if thing is not None else ())
        v._now = SimpleNamespace(pose_xy_yaw=st.pose_xy_yaw, pose_valid=st.pose_valid,
                                 cans_world_xy=np.vstack([st.cans_world_xy, (np.nan, np.nan) if thing is None else thing.xy]),
                                 can_known=np.append(st.can_known, thing is not None)), cs
        v._target_now = lambda _: s._target_now(st)
        v.no_progress_steps = s.no_progress_steps
        v.rl = SimpleNamespace(tc=s.rl.tc, obs_v2=s.rl.obs_v2 if thing is None else self._obs(thing))
        return v

    def _obs(self, thing) -> np.ndarray:
        """obs_v2 with the thing in one of the three places for other cans; the two nearest cans keep theirs."""
        s = self.real
        st, tc, obs = s._now[0], s.rl.tc, s.rl.obs_v2.copy()
        x, y, yaw = (float(v) for v in st.pose_xy_yaw)
        dx, dy = float(thing.xy[0]) - x, float(thing.xy[1]) - y
        me = (math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy)
        rel = st.cans_body()
        cans = sorted((math.hypot(*rel[k]), *rel[k], st.can_age_steps[k], k in s.order.avoid) for k in range(4)
                      if k != tc and st.can_known[k] and np.isfinite(rel[k]).all())
        rows = sorted(cans[:2] + [(math.hypot(*me), *me, thing.age, True)])
        obs[12:24], obs[39:42] = np.tile((0.0, 0.0, 0.0, 1.0), 3), 0.0
        for i, (_, a, b, age, marked) in enumerate(rows):
            obs[12 + 4 * i:16 + 4 * i] = np.clip(a, -1.6, 1.6), np.clip(b, -1.6, 1.6), 1.0, np.clip(age / MAX_AGE_NORM, 0, 1)
            obs[39 + i] = float(marked)
        return obs

    def act_greedy(self, obs, mask=None) -> int:
        me = np.array(self.real._now[0].pose_xy_yaw[:2], float)
        close = [t for t in self.unknown() if marked_close(self._view(t))] if self.real._now[0].pose_valid else []
        thing = min(close, key=lambda t: math.dist(t.xy, me), default=None)
        self._view(thing)
        before = self.avoid_steps
        a = super().act_greedy(obs, mask)
        if thing is not None and self.avoid_steps > before:
            self.ids.add(thing.id)
        return a


def build_bridge(sim, stack, seed: int) -> OpenNets:
    from sim.frame_oracle import OracleError, SimOracle
    oracle, things, see = SimOracle(sim, seed, OracleError.some()), OpenMap(), stack.observe
    stack.rl.net = net = OpenNets(stack.rl.net, stack, things, can_looks())

    def observe(*a, **k):
        out, pf = see(*a, **k), stack.pf
        things.update(oracle.look(), pf.pose if pf.pose_valid else None, *oracle.head())
        return out
    stack.observe = observe
    return net


# -- the tasks ------------------------------------------------------------------------------------------------------------
def task(i: int, seeds=SEEDS) -> dict:
    sc = B.make_scene("push_cross", seeds[i // EACH], i % EACH)
    sc["cans"] = {int(k): list(v) for k, v in sc["cans"].items()}
    return dict(set="goal", i=i, scene=sc, commands=[*A.goal_commands(sc["task"])[:2], "<RELEASE _ _ _>"], slip=bool(i // 8 % 2), marked=None)


def place_beside(sim, sc: dict, rng) -> dict:
    """The one unknown thing 0 to 10 cm beside the straight way robot -> can or can -> goal. -> where"""
    f, a = sim.foreign[0], sim._foreign_adr(0)
    me, can = np.array(sim.robot_pose()[:2]), np.array(sc["cans"][sc["task"] // 2], float)
    goal = np.array([(-0.63, 0.63)[sc["task"] % 2], 0.0])
    cans = sim.cans_xyz()[:, :2]
    for _ in range(5000):
        leg = int(rng.integers(2))
        p, q = ((me, can), (can, goal))[leg]
        u = (q - p) / math.hypot(*(q - p))
        beside = rng.uniform(0, BESIDE_M)
        at = p + rng.uniform(0.3, 0.75) * (q - p) + rng.choice([-1.0, 1.0]) * beside * np.array([-u[1], u[0]])
        if abs(at[0]) < 0.58 and abs(at[1]) < 0.34 and math.dist(at, me) > 0.18 + f["radius"] and all(math.dist(at, c) > 0.045 + f["radius"] for c in cans):
            sim.data.qpos[a:a + 3] = *at, f["height"] / 2
            return dict(leg=("before", "after")[leg], beside_cm=round(100 * float(beside), 1))
    raise RuntimeError("no place beside the way")


def _start(netresearch: str) -> None:
    from robot.profile import live_defaults
    A._start(PROFILE, "gyro", live_defaults(PROFILE)["rl_weights"], netresearch)


def _work(job) -> dict:
    if B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + B._W["init_error"])
    arm, i, pilot = job
    what, _, how = arm.partition(":")
    t = task(i, PILOT if pilot else SEEDS)

    def prepare(sim, stack):
        import mujoco
        info = place_beside(sim, t["scene"], np.random.default_rng([WORLD, 1, i])) if what == "way" else {}
        mujoco.mj_forward(sim.model, sim.data)
        start = [x["xy"] for x in sim.foreign_things()]
        net = build_bridge(sim, stack, i) if how == "bridge" else None

        def finish() -> dict:
            end = sim.foreign_things()
            moved = [round(100 * math.dist(a, b["xy"]), 1) for a, b in zip(start, end)] + [99.0] * (len(start) - len(end))
            return dict(arm=arm, things=len(start), kinds=[f["kind"] for f in sim.foreign], moved_cm=moved, **info,
                        **({"shown": len(net.ids)} if net else {}))
        return finish
    return A.run_task(("goal", i, PROFILE, "gyro"), t, [WORLD, 0, i], dict(foreign={"none": (0, 0), "some": (1, 3), "way": (1, 1)}[what]), prepare)


# -- what came out --------------------------------------------------------------------------------------------------------
def at_14(r: dict) -> bool:
    return not r["help"] and bool(r["down"]) and bool(r["down"]["at_14"])


def most(r: dict) -> float:
    return max(r["moved_cm"], default=0.0)


GOOD = {"at the goal (10.5 cm)": lambda r: r["solved"], "at the goal (14 cm)": at_14, "no thing moved over 2 cm": lambda r: most(r) <= TOUCHED_CM,
        "no thing moved over 5 cm": lambda r: most(r) <= PUSHED_CM, "at the goal (10.5) and no thing over 5 cm": lambda r: r["solved"] and most(r) <= PUSHED_CM}


def report(file: str) -> dict:
    arms: dict = {}
    for line in Path(file).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        arms.setdefault(r["arm"], {})[r["i"]] = r
    for a, rows in arms.items():
        v = list(rows.values())
        print(f"{a:12} n {len(v)} | " + ", ".join(f"{k} {100 * np.mean([g(r) for r in v]):.0f} %" for k, g in GOOD.items())
              + f" | help {sum(r['help'] for r in v)}, wrong can grabbed {sum(r['wrong_capture'] for r in v)}, steps {np.median([r['steps'] for r in v]):.0f}, "
              f"own pose {np.median([r['down']['pose_cm'] for r in v if r['down']]):.1f} cm, second net drove in {sum(r['avoid_net_steps'] > 0 for r in v)}, gave back in {sum(r['handed_over'] > 0 for r in v)}")
    for new, old in (("some:today", "none"), ("way:today", "none"), ("some:bridge", "some:today"), ("way:bridge", "way:today")):
        if new in arms and old in arms:
            same = sorted(set(arms[new]) & set(arms[old]))
            for k, g in GOOD.items():
                if old == "none" and "thing" in k:
                    continue
                q = A.paired({i: arms[new][i] for i in same}, {i: arms[old][i] for i in same}, g)
                print(f"{new} against {old}, {k}: {q['new']} and {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
    return arms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--n", type=int, default=len(SEEDS) * EACH)
    r.add_argument("--pilot", action="store_true", help="scenes that are used up, to try it out")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--netresearch", default=str(B.HEXAPUSH.parent / "NetResearch"))
    sub.add_parser("report").add_argument("file")
    a = ap.parse_args()
    if a.cmd == "report":
        report(a.file)
        return
    out = Path(a.out)
    have = {(x["arm"], x["i"]) for x in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs = [(arm, i, a.pilot) for i in range(a.n) for arm in a.arms.split(",") if (arm, i) not in have]
    t0 = time.time()
    with Pool(a.procs, initializer=_start, initargs=(a.netresearch,)) as pool, out.open("a", encoding="utf-8") as f:
        for k, x in enumerate(pool.imap_unordered(_work, jobs), 1):
            print(json.dumps(x), file=f, flush=True)
            if k % 50 == 0 or k == len(jobs):
                print(f"{k} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
