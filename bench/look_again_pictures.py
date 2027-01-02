"""The target can stands behind another one: does it help to say "look from beside another can" instead of "turn on the spot and try again"?
With pictures (ProveNet wiki/20 14.11, experiment). The training world reports covered cans too often, there the question cannot be answered.

    python -m bench.look_again_pictures --n 100 --out x.jsonl [--arms orient,beside,near] [--pilot]

robot_v5 with a gyro, target can to an empty goal board, every second scene with another gait. What is sent after FAILED is a script here, no LLM:
    orient  ORIENT, then the order again (the advice of today)
    beside  GO beside a can the robot knows, in the order of the colours, the next time beside another one, then the order again
    near    the same, the can nearest to the robot first (by the robot's own map)
At most two new views in every arm, then a GRAB that ends with not_found is the end. Any other failure: the rest of the order again, at most twice."""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench import accept_obs_v2 as A
from bench import accept_push_62_pictures as V
from robot.language.world import CAN_COLORS

ARMS, SEED, PILOT, VIEWS, AGAIN, STEPS = ("orient", "beside", "near"), 20270112, 20270111, 2, 2, 700


class Outside:
    """What the one who gives the order says after a failure. Knows only what the robot knows."""

    def __init__(self, arm: str, plan: list[str], tc: int):
        self.arm, self.plan, self.tc, self.been, self.views, self.again, self.sent = arm, plan, tc, [], 0, 0, []

    def says(self, failed: str, command: str, held, known: dict, me) -> list[str]:
        plan = self.plan if held is None else self.plan[1:]
        looking = command.startswith("<GO ")                                # that place could not be reached: another one, the same view
        if looking or failed == "not_found" and held is None and command.startswith("<GRAB "):
            if not looking and self.views >= VIEWS:
                return []
            self.views += not looking
            cans = [k for k in known if k != self.tc and k not in self.been]
            if self.arm == "near":
                cans.sort(key=lambda k: math.dist(known[k], me))
            if self.arm == "orient" or not cans:
                return ["<ORIENT _ _ _>", *plan]
            self.been.append(cans[0])
            return [f"<GO _ <beside near _ <can {CAN_COLORS[cans[0]]} _ _ _ _> _> _>", *plan]
        self.again += 1
        return plan if self.again <= AGAIN else []


def prepare(t: dict, arm: str, seed: int):
    before = V.prepare(t, seed)

    def start(sim, s):
        finish, who = before(sim, s), Outside(arm, list(t["commands"]), t["scene"]["task"] // 2)
        decide, fails = s.decide, []

        def decides(*a, **k):
            out = decide(*a, **k)
            if s.failed:
                st, command = s._now[0], s.commands[min(s.i, len(s.commands) - 1)]
                known = {c: tuple(st.cans_world_xy[c]) for c in range(4) if s.pf.cans_known()[c]}
                fails.append((s.failed, command.split(" ")[0][1:]))
                cmds = who.says(s.failed, command, s.held, known, st.pose_xy_yaw[:2])
                if cmds:
                    s.follow_up(cmds, "llm")
                    who.sent.append(cmds[0])
            return out
        s.decide = decides
        return lambda: dict(finish(), arm=arm, fails=fails, sent=who.sent)
    return start


def _start() -> None:
    from robot.profile import live_defaults
    A.STEPS = STEPS
    A._start(V.PROFILE, "gyro", live_defaults(V.PROFILE)["rl_weights"], str(A.B.HEXAPUSH.parent / "NetResearch"))


def run(job) -> dict:
    if A.B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + A.B._W["init_error"])
    arm, i, seed = job
    t = V.task("hidden", i, seed)
    return A.run_task(("hidden", i, V.PROFILE, "gyro"), t, [seed, 0, i], prepare=prepare(t, arm, seed))


def report(file: str) -> None:
    rows: dict = {}
    for r in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines()):
        rows.setdefault(r["arm"], {})[r["i"]] = r
    for arm, d in sorted(rows.items(), key=lambda x: ARMS.index(x[0])):
        v = list(d.values())
        first = [r for r in v if r["fails"] and r["fails"][0] == ["not_found", "GRAB"]]
        line = (f"{arm:7} n {len(v)} | at the goal {100 * np.mean([r['solved'] for r in v]):.0f} %, up to 14 cm {100 * np.mean([V.at_14(r) for r in v]):.0f} %, not found at first "
                f"{len(first)}: then on the map {sum(r['on_map'] for r in first)}, at the goal {sum(r['solved'] for r in first)} | GO failed "
                f"{sum(f[1] == 'GO' for r in v for f in r['fails'])}, another can moved over 5 cm {100 * np.mean([r['foreign_cm'] > 5 for r in v]):.0f} %, steps {np.median([r['steps'] for r in v]):.0f}")
        if arm != "orient" and set(d) == set(rows.get("orient", ())):
            q = A.paired(d, rows["orient"], lambda r: r["solved"])
            line += f" | against orient +{q['won']} -{q['lost']} p {q['p']:.4f}"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--pilot", action="store_true", help="other scenes, to try the program")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time()
    have = {(r["arm"], r["i"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs = [(m, i, PILOT if a.pilot else SEED) for i in range(a.n) for m in a.arms.split(",") if (m, i) not in have]
    with Pool(a.procs, initializer=_start) as pool, out.open("a", encoding="utf-8") as f:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), file=f, flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s")
    report(a.out)


if __name__ == "__main__":
    main()
