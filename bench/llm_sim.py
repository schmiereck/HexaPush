"""A small LLM steers the simulated robot (ProveNet wiki/20 section 13, step 5b): real physics, measured picture errors, real failures.

    python -m bench.llm_sim --model <name> [--cases t01,v03] [--seeds 0] [--noise <file>] [--out result.jsonl]
    python -m bench.llm_sim --right ...         # no LLM: sends the right commands and follows the advice after FAILED

Both sides talk only over CommandLink (GET /status, POST /command), the same interface as on the robot. SimRobot is RLPushEnvV2 (the
robot's own CommandStack, no pictures) behind that link; LinkRobot is the side of the LLM and knows nothing but the link, so it works
with live_fsm --command-port as well. No overhead camera, no hints: the LLM gets what the robot itself believes. What counts is where
the cans really are. --right shows how much is lost by the driving alone; only what is missing beyond that is the LLM's.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from bench.llm_dry import CANS, CASES, NEXT, Case, converse, misunderstood, needless, ollama, unload
from robot.language.describe import statement
from robot.language.geometry import CAN_R, MeaningError, can_thing
from robot.language.grammar import render
from robot.language.resolver import Refusal, goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState
from robot.planner.command_link import ORIGIN, CommandLink
from robot.planner.rl_push import load_rl_checkpoint
from robot.profile import live_defaults
from sim.rl_push_env_v2 import RLPushEnvV2

NOISE = Path(__file__).resolve().parents[2] / "NetResearch" / "results" / "obsv2_noise_v1b.json"
STEPS = 250                     # for one sequence of commands, then FAILED unreachable as in live_fsm
UNLOAD_EVERY = 10
MOVED_M = 0.05                  # a can that should have stayed: pushed further than this
JITTER_M = 0.03
SIM_CASES = tuple(c for c in CASES if not c.faults)         # failures happen by themselves here


class SimRobot:
    """The simulated robot behind a CommandLink. It stands at its known start and waits, with the can in the gripper if the case
    wants it. No ORIENT first: that would swap the exact start pose for one that is 9 cm and 11 deg off (median of 60)."""

    def __init__(self, env: RLPushEnvV2, case: Case, seed: int):
        self.env, self.case = env, case
        r = np.random.default_rng([5, seed])
        cans = {CAN_COLORS.index(c): [round(v + float(r.uniform(-JITTER_M, JITTER_M)), 3) for v in xy] for c, xy in CANS.items()}
        env.reset(seed, scene=dict(task=0, robot=[0.0, 0.0, 0.0], cans=cans), slip=True)
        s = env.stack
        s.commands[:] = [f"<GRAB <can {case.held} _ _ _ _> _ _>"] if case.held else []
        s.finished = not s.commands
        s._point_tc()
        env._vote_for = s.expert.tc
        self.cans0 = env.cans.copy()
        self.carried_from: dict[int, tuple] = {}            # can -> true pose at the start of its last TRANSPORT: what "left" means
        self.link = CommandLink(0, wait_sec=3600.0)
        self.url = f"http://127.0.0.1:{self.link.port}"
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        env, s, since, order = self.env, self.env.stack, 0, None
        try:
            while True:
                if since + 1 >= STEPS and not s.asks:
                    s.give_up()
                a = env._frame()
                if s.order is not order:
                    order = s.order
                    if order is not None and order.action == "TRANSPORT":
                        self.carried_from[order.can] = tuple(env.pose)
                self.link.publish(state="running", step=env.t, **s.status())
                if s.asks:
                    if not self.link.wait(lambda cmds, **hints: s.follow_up(cmds, ORIGIN, **hints)):
                        return
                    since = 0
                    continue
                env._move(a)
                since += 1
        except BaseException as e:                          # the other side must not wait for ever
            self.error = e
        finally:
            self.link.close()

    def judge(self) -> list[str]:
        """What is really wrong in the end; empty = solved."""
        env, case, bad = self.env, self.case, []
        true = {k: tuple(env.cans[k]) for k in range(4)}
        for c, to in case.expect.items():
            k = CAN_COLORS.index(c)
            w = WorldState(self.carried_from.get(k, tuple(env.pose)), dict(true), {}, k)
            try:
                there = goal_margin(resolve(f"<TRANSPORT _ {to} _>", w, "planner").goal, true[k], CAN_R, w) >= 0
            except (Refusal, MeaningError):
                there = False
            if not there:
                bad.append(f"{c} is not where it should be")
        if env.held.any():
            bad.append("a can is still in the gripper")
        moved = self.moved()
        if case.avoid and moved[case.avoid] > 0.02:
            bad.append(f"{case.avoid} was touched")
        if not case.expect:
            bad += [f"{c} was moved" for c, m in moved.items() if m > MOVED_M]
        if case.at:
            o = resolve(f"<GO _ {case.at} _>", WorldState((0.3, 0.3, 0.0), dict(true)), "human")
            if math.dist(o.target_xy, env.pose[:2]) > 0.10:
                bad.append("the robot is not where it should be")
        if case.faces:
            gx = {"A": -0.75, "B": 0.75}[case.faces]
            if abs(math.remainder(math.atan2(-env.pose[1], gx - env.pose[0]) - env.pose[2], math.tau)) > math.radians(20):
                bad.append("the robot looks elsewhere")
        return bad

    def moved(self) -> dict[str, float]:
        return {c: float(math.dist(self.env.cans[k], self.cans0[k])) for k, c in enumerate(CAN_COLORS)}


class LinkRobot:
    """The side of the LLM: the robot as it can be reached over CommandLink, in the simulator or live."""

    def __init__(self, url: str, timeout: float = 600.0):
        self.url, self.timeout, self.seen, self.start = url, timeout, 0, 0
        self.last = self._wait()
        self.seen, self.start, self.fresh = len(self.last["log"]), self.last["index"], True

    def _http(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        q = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(q, timeout=30) as f:
                return f.status, json.load(f)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def _wait(self) -> dict:
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            _, s = self._http("/status")
            if s.get("state") == "waiting":
                return s
            time.sleep(0.05)
        raise TimeoutError("the robot does not come to a stand")

    def status(self) -> dict:
        """The part of /status an LLM needs, in the form of DryRobot. RUNNING and what the robot repaired by itself is left out."""
        s = self.last
        new = [t for _, t in s["log"][self.seen:]]
        reports = [t for t in new if t.startswith("<DONE ")] + ([t for t in new if t.startswith("<FAILED ")][-1:] if s["failed"] else [])
        cans = []
        if s["pose"] is not None and s["failed"] != "pose_unknown":
            w = WorldState(tuple(s["pose"]), {CAN_COLORS.index(c): tuple(xy) for c, xy in s["cans"].items()}, {},
                           None if s["held"] is None else CAN_COLORS.index(s["held"]))
            cans = [render(statement(can_thing(k, xy), w)) for k, xy in sorted(w.cans.items())]
        return dict(reports=reports, failed=None if self.fresh else s["failed"], held=s["held"], cans=cans, done=s["index"] - self.start)

    def command(self, texts: list[str]) -> None:
        """Raises MeaningError with the text of the robot for a bad sentence. Comes back when the robot stands again."""
        code, answer = self._http("/command", {"commands": texts})
        if code == 400:
            raise MeaningError(answer.get("error", "bad sentence"))
        if code != 200:
            raise RuntimeError(f"/command: {code} {answer}")
        self.seen, self.start, self.fresh = len(self.last["log"]), self.last["index"], False
        self.last = self._wait()

    def end(self) -> None:
        self._http("/end", {})


def right_commands(case: Case):
    """Instead of an LLM: the right commands, after FAILED exactly what the plain words advise."""
    plan = list(case.good[0]) if case.good else []
    if case.held:
        plan.insert(0, f"<GRAB <can {case.held} _ _ _ _> _ _>")         # already done, needed when the can slips out

    def ask(talk) -> str:
        last, rest = talk[-1]["content"], []
        if len(talk) == 2:
            rest = plan[1:] if case.held else plan
        elif " FAILED (" in last:
            failed = last.split("): ", 1)[1].split(". The ", 1)[0]
            at = ask.at + plan[ask.at:].index(failed) if failed in plan[ask.at:] else ask.at    # ORIENT is not in the plan
            if NEXT["lost"] in last:
                at = max((j for j in range(at + 1) if plan[j].startswith("<GRAB ")), default=at)
            if any(text in last for why, text in NEXT.items() if why != "ambiguous"):
                rest = plan[at:]
            if NEXT["not_found"] in last:                                # pose_unknown has the same advice
                rest = ["<ORIENT _ _ _>"] + rest
        ask.at = len(plan) - len([c for c in rest if c != "<ORIENT _ _ _>"])
        return json.dumps({"commands": rest, "say": ""})
    ask.at = 0
    return ask


def run_sim_case(env: RLPushEnvV2, case: Case, seed: int, ask) -> dict:
    sim = SimRobot(env, case, seed)
    try:
        robot = LinkRobot(sim.url)
        if case.held and robot.last["held"] != case.held:
            return dict(case=case.name, seed=seed, ok=None, wrong=["the can was not in the gripper at the start"])
        c = converse(robot, case.text, ask)
        end, sent = c.pop("end"), c.pop("sent")
        wrong = sim.judge() + ([] if end == "finished" else [end])
        fails = [m["content"].split("FAILED (")[1].split(")")[0] for m in c["talk"] if m["role"] == "user" and "FAILED (" in m["content"]]
        return dict(case=case.name, seed=seed, ok=not wrong, wrong=wrong, failed=fails, steps=env.t, needless_avoid=needless(case, sent), misunderstood=misunderstood(case, sent),
                    moved_cm={k: round(100 * v, 1) for k, v in sim.moved().items()}, **c)
    finally:
        if sim.thread.is_alive():
            try:
                urllib.request.urlopen(urllib.request.Request(sim.url + "/end", b"{}"), timeout=5).close()
            except OSError:
                pass
        sim.thread.join(30)
        if sim.error is not None:
            raise sim.error


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="")
    ap.add_argument("--right", action="store_true", help="no LLM: the right commands")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--cases", default="", help="names, comma separated; default all without a given fault")
    ap.add_argument("--seeds", default="0", help="comma separated: other places of the cans (3 cm) and other errors")
    ap.add_argument("--noise", default=str(NOISE))
    ap.add_argument("--profile", default="robot_v5")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if bool(a.model) == a.right:
        ap.error("either --model or --right")
    net, _ = load_rl_checkpoint(live_defaults(a.profile)["rl_weights"])
    env = RLPushEnvV2(a.noise, net=net, tasks="deliver", profile=a.profile, carrying_scale=None, gyro_p=1.0, lying_p=0.0, lost_alarm="ask")
    names, rows, out = [n for n in a.cases.split(",") if n], [], open(a.out, "w", encoding="utf-8") if a.out else None
    llm = None if a.right else ollama(a.model, a.url)
    for seed in map(int, a.seeds.split(",")):
        for c in SIM_CASES:
            if names and c.name not in names:
                continue
            r = run_sim_case(env, c, seed, llm or right_commands(c))
            rows.append(r)
            if a.model and len(rows) % UNLOAD_EVERY == 0:
                unload(a.model, a.url)
            print(f"{c.name} seed {seed} {'-- ' if r['ok'] is None else 'ok ' if r['ok'] else 'NO '} turns {r.get('turns', 0)} FAILED {','.join(r.get('failed', [])) or '-'}"
                  f"  {c.text}  {'; '.join(r['wrong'])}", flush=True)
            if out:
                print(json.dumps(dict(model=a.model or "right commands", **r), ensure_ascii=False), file=out, flush=True)
    env.close()
    k = [r for r in rows if r["ok"] is not None]
    print(f"understood {sum(not r['misunderstood'] for r in k)} of {len(k)}, solved {sum(r['ok'] for r in k)}, without any FAILED {sum(r['ok'] and not r['failed'] for r in k)}, not started {len(rows) - len(k)}")


if __name__ == "__main__":
    main()
