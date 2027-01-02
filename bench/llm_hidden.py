"""The can the human wants stands behind another one: what advice after FAILED not_found helps, and does the LLM follow it? (ProveNet wiki/20 14.9)

    python -m bench.llm_hidden --arms orient,beside,near,behind --n 48 --out x.jsonl       # scripts instead of an LLM, several at a time
    python -m bench.llm_hidden --model qwen3:4b-instruct --n 30 --out y.jsonl              # the LLM with the instructions as they are, one at a time

"Bring the <colour> can to goal <A or B>." in scenes in which another can stands in the line of sight. Where to look is said from outside, over the
same link as on the robot (bench/llm_sim.py); how to get there and to look around is the robot's own business. Scripts after not_found:
    orient   turn on the spot and try again (the advice up to 2027-01-01)        beside   GO beside a known can, the first of the list, then the next
    near     the same, the nearest known can first                               behind   GO behind the nearest known can, seen from the robot
--covered: a can whose middle is covered is never reported. The error model reports it in 18 % of the steps, as measured live, but cans
half in view count there too; with pictures a can right behind another one is hardly ever seen (wiki/20 14.11)."""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench.llm_dry import NEXT, Case, bring, goal, ollama, unload
from bench.llm_sim import NOISE, Remember, right_commands, run_sim_case
from robot.language.world import CAN_COLORS

SCRIPTS, SEED, TRIES = ("orient", "beside", "near", "behind"), 1_623_000_000, 2
_W: dict = {}


def scene(i: int) -> tuple[dict, Case]:
    from sim.rl_push_env_v2 import make_task
    sc = make_task("hidden", np.random.default_rng(SEED + i))[0]
    c, g = CAN_COLORS[sc["task"] // 2], "AB"[sc["task"] % 2]
    return sc, Case(f"hid{i}", f"Bring the {c} can to goal {g}.", (bring(c, goal(g)),), {c: goal(g)})


class Script:
    """The right commands; after not_found of a GRAB the advice of this arm, at most TRIES times."""

    def __init__(self, case: Case, how: str):
        self.right, self.how, self.plan, self.robot, self.been = right_commands(case), how, list(case.good[0]), None, []

    def __call__(self, talk) -> str:
        last = talk[-1]["content"]
        if self.how == "orient" and " FAILED (" in last:         # the advice up to then
            return self.right([*talk[:-1], {**talk[-1], "content": last.replace(NEXT["not_found"], NEXT["nothing_known"])}])
        if " FAILED (" not in last:
            return self.right(talk)
        s = self.robot.last
        want = self.plan[0].split("<can ")[1].split(" ")[0]
        go_failed = "): <GO " in last
        if not go_failed and not ("): <GRAB " in last and "(not_found)" in last):
            return self.right(talk)
        cans = [c for c in s["cans"] if c not in (want, *self.been)]
        if self.how != "beside":
            cans.sort(key=lambda c: math.dist(s["cans"][c], s["pose"][:2]))
        if not cans or not go_failed and len(self.been) >= TRIES:
            return json.dumps({"commands": self.plan if go_failed else [], "say": ""})
        self.been.append(cans[0])
        return json.dumps({"commands": [f"<GO _ <{'behind' if self.how == 'behind' else 'beside'} near _ <can {cans[0]} _ _ _ _> _> _>", *self.plan], "say": ""})


def _start(noise: str, covered: bool = False) -> None:
    from robot.planner.rl_push import load_rl_checkpoint
    from robot.profile import live_defaults
    from sim.rl_push_env_v2 import RLPushEnvV2
    net, _ = load_rl_checkpoint(live_defaults("robot_v5")["rl_weights"])
    _W["env"] = {g: RLPushEnvV2(noise, net=net, tasks="deliver", profile="robot_v5", carrying_scale=None, gyro_p=g, lying_p=0.0, lost_alarm=None) for g in (0.0, 1.0)}
    for u in (u["hidden"] for e in _W["env"].values() for m in e.noises for u in m.unseen_can or ()) if covered else ():
        u.p = u.seen = u.missed = 0.0


def run(job, llm=None) -> dict:
    arm, i = job
    sc, case = scene(i)
    r = run_sim_case(_W["env"][float(i % 2 == 0)], case, SEED + i, llm or Script(case, arm), scene=sc)
    r.pop("talk", None) if llm is None else None
    return dict(arm=arm, i=i, **r)


def followed(r: dict) -> list[bool]:
    """After every not_found of a GRAB: was the next answer GO to another can the robot knows, then the same GRAB?"""
    out = []
    for why, command, cans, nxt in r.get("after", ()):
        if why == "not_found" and command.startswith("<GRAB ") and cans:
            out.append(len(nxt) > 1 and nxt[0].startswith("<GO ") and any(f"<can {c} " in nxt[0] for c in cans) and nxt[1] == command)
    return out


def report(file: str) -> None:
    from bench.accept_obs_v2 import paired
    rows: dict = {}
    for r in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines()):
        rows.setdefault(r["arm"], {})[r["i"]] = r
    for arm, d in rows.items():
        v = list(d.values())
        nf = [r for r in v if "not_found" in r["failed"]]
        line = f"{arm:8} n {len(v)} | at the goal {100 * np.mean([bool(r['at_10']) for r in v]):.0f} %, steps {np.median([r['steps'] for r in v]):.0f}, turns {np.mean([r['turns'] for r in v]):.1f}, " \
               f"not found at first in {len(nf)}, of these at the goal {sum(bool(r['at_10']) for r in nf)}, GO sent in {sum(any(t.startswith('<GO ') for t in r['sent']) for r in v)}"
        if any("after" in r for r in v):
            f = [x for r in v for x in followed(r)]
            line += f", advice followed {sum(f)} of {len(f)}"
        if "orient" in rows and arm != "orient" and set(d) == set(rows["orient"]):
            q = paired(d, rows["orient"], lambda r: bool(r["at_10"]))
            line += f" | against orient +{q['won']} -{q['lost']} p {q['p']:.4f}"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(SCRIPTS))
    ap.add_argument("--model", default="")
    ap.add_argument("--name", default="llm", help="name of the arm with --model")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--memory", default="")
    ap.add_argument("--covered", action="store_true")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--noise", default=str(NOISE))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, arms = Path(a.out), [a.name] if a.model else a.arms.split(",")
    have = {(r["arm"], r["i"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs, t0 = [(m, i) for i in range(a.first, a.first + a.n) for m in arms if (m, i) not in have], time.time()
    with out.open("a", encoding="utf-8") as f:
        if a.model:
            _start(a.noise, a.covered)
            llm = Remember(ollama(a.model, a.url), a.memory)
            try:
                for n, j in enumerate(jobs, 1):
                    print(json.dumps(run(j, llm), ensure_ascii=False), file=f, flush=True)
                    if n % 10 == 0:
                        unload(a.model, a.url)
            finally:
                unload(a.model, a.url)
        else:
            with Pool(a.procs, initializer=_start, initargs=(a.noise, a.covered)) as pool:
                for r in pool.imap_unordered(run, jobs):
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s")
    report(a.out)


if __name__ == "__main__":
    main()
