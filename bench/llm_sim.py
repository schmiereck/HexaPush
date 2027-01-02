"""A small LLM steers the simulated robot (ProveNet wiki/20 section 13, step 5b): real physics, measured picture errors, real failures.

    python -m bench.llm_sim --model <name> [--cases t01,v03] [--seeds 0] [--noise <file>] [--out result.jsonl]
    python -m bench.llm_sim --group y --scatter 63 ...      # only these cases, cans drawn anew for every case and seed
    python -m bench.llm_sim --right ...         # no LLM: sends the right commands and follows the advice after FAILED

Both sides talk only over CommandLink (GET /status, POST /command), the same interface as on the robot. SimRobot is RLPushEnvV2 (the
robot's own CommandStack, no pictures) behind that link; LinkRobot (bench/llm_link.py) is the side of the LLM and knows nothing but
the link; bench/llm_live.py steers live_fsm with it. No overhead camera, no hints: the LLM gets what the robot itself believes. What counts is where
the cans really are. --right shows how much is lost by the driving alone; only what is missing beyond that is the LLM's.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench.llm_dry import CANS, CASES, ENDED, NEXT, Case, Session, bring, converse, goal, misunderstood, needless, ollama, unanswered, unload
from bench.llm_link import LinkRobot
from bench.sim_obstacle import make_scene
from robot.language.geometry import CAN_R, MeaningError
from robot.language.grammar import parse
from robot.language.resolver import Refusal, goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState
from robot.planner.command_link import ORIGIN, CommandLink
from robot.planner.rl_push import load_rl_checkpoint
from robot.profile import live_defaults
from sim.rl_push_env_v2 import RLPushEnvV2

NOISE = Path(__file__).resolve().parents[2] / "NetResearch" / "results" / "obsv2_noise_v2b.json"
STEPS = 250                     # for one sequence of commands, then FAILED unreachable as in live_fsm
UNLOAD_EVERY = 10
MOVED_M = 0.05                  # a can that should have stayed: pushed further than this
JITTER_M = 0.03
SIM_CASES = tuple(c for c in CASES if not c.faults and not c.find)         # failures happen by themselves here; looking for cans: dry test


class SimRobot:
    """The simulated robot behind a CommandLink. It stands at its known start and waits, with the can in the gripper if the case
    wants it. No ORIENT first: that would swap the exact start pose for one that is 9 cm and 11 deg off (median of 60)."""

    def __init__(self, env: RLPushEnvV2, case: Case, seed: int, scatter: int | None = None, scene: dict | None = None):
        self.env, self.case = env, case
        r = np.random.default_rng([5, seed])
        cans = {CAN_COLORS.index(c): [round(v + float(r.uniform(-JITTER_M, JITTER_M)), 3) for v in xy] for c, xy in CANS.items()}
        if scatter is not None:             # as in a live run: cans anywhere, robot in the middle looking at goal B (even numbers)
            e = 2 * (100 * seed + [c.name for c in CASES].index(case.name))
            cans, seed = make_scene("full_trip", scatter, e)["cans"], 10 ** 6 * scatter + e
        env.reset(seed, scene=scene or dict(task=0, robot=[0.0, 0.0, 0.0], cans=cans), slip=True)
        s = env.stack
        s.commands[:] = [f"<GRAB <can {case.held} _ _ _ _> _ _>"] if case.held else []
        s.finished = not s.commands
        s._point_tc()
        env._vote_for = s.expert.tc
        self.cans0 = env.cans.copy()
        self.carried_from: dict[int, tuple] = {}            # can -> true pose at the start of its last TRANSPORT: what "left" means
        self.carry = self.slip = 0                          # TRANSPORT gives up / the can jumps out of the gripper after so many steps; 0 = never
        self.link = CommandLink(0, wait_sec=3600.0)
        self.url = f"http://127.0.0.1:{self.link.port}"
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def next_order(self, case: Case) -> None:
        """Another order to the same robot; only while it stands and waits. What is judged starts here."""
        self.case, self.cans0, self.carried_from = case, self.env.cans.copy(), {}
        self.carry = self.slip = 0
        self.hide(None)

    def hide(self, color: str | None) -> None:
        """A can the robot does not see: it stands there, but every picture misses it."""
        p, k = self.env.percept, None if color is None else CAN_COLORS.index(color)
        p.__dict__.pop("sight", None)
        if k is not None:
            sight = p.sight
            p.sight = lambda rel, *a: sight(np.where(np.arange(len(rel))[:, None] == k, -50.0, rel), *a)

    def _jump(self, k: int) -> None:
        """The can is taken out of the gripper and stands at the free place of these that is farthest from everything."""
        env, sim = self.env, self.env.sim
        spots = [(x, y) for x in (-0.35, 0.0, 0.35) for y in (-0.25, 0.0, 0.25)]
        things = [tuple(env.pose[:2]), *(tuple(c) for j, c in enumerate(env.cans) if j != k)]
        a, xy = sim.can_adr[k], max(spots, key=lambda p: min(math.dist(p, t) for t in things))
        sim.data.qpos[a:a + 7] = (*xy, sim.data.qpos[a + 2], 1, 0, 0, 0)
        env._truth()

    def _run(self) -> None:
        env, s, since, order, carried = self.env, self.env.stack, 0, None, 0
        try:
            while True:
                if (since + 1 >= STEPS and not s.getting_on() or self.carry and carried >= self.carry) and not s.asks:
                    s.give_up()
                a = env._frame()
                if s.order is not order:
                    order, carried = s.order, 0
                    if order is not None and order.action == "TRANSPORT":
                        self.carried_from[order.can] = tuple(env.pose)
                self.link.publish(state="running", step=env.t, **s.status())
                if s.asks:
                    if not self.link.wait(lambda cmds: s.follow_up(cmds, ORIGIN)):
                        return
                    since = carried = 0
                    continue
                env._move(a)
                since += 1
                if s.order is not None and s.order.action == "TRANSPORT":
                    carried += bool(env.held[s.order.can]) or not self.slip
                    if self.slip and carried == self.slip:      # every time it has the can again
                        self._jump(s.order.can)
                        carried = 0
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

    def delivered(self, half: float) -> bool | None:
        """All cans that were to go to a goal stand there, at most `half` beside its middle, and the gripper is empty."""
        env, ok = self.env, not self.env.held.any()
        if not self.case.expect or not all("<goal " in to for to in self.case.expect.values()):
            return None
        for c, to in self.case.expect.items():
            k = CAN_COLORS.index(c)
            o = resolve(f"<TRANSPORT _ {to} _>", WorldState(tuple(env.pose), {k: tuple(env.cans[k])}, {}, k), "planner")
            x, y = env.cans[k]
            dy = abs(y - o.goal.anchor.xy[1])
            ok &= dy <= half and goal_margin(o.goal, (x, o.goal.anchor.xy[1]), CAN_R, WorldState(tuple(env.pose), {}, {}, k)) >= 0
        return bool(ok)

    def moved(self) -> dict[str, float]:
        return {c: float(math.dist(self.env.cans[k], self.cans0[k])) for k, c in enumerate(CAN_COLORS)}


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
            ask.at = at if rest else len(plan)
            if NEXT["nothing_known"] in last:                            # pose_unknown has the same advice
                rest = ["<ORIENT _ _ _>"] + rest
            elif NEXT["not_found"] in last:
                want, known = parse(plan[at])["object.color"], re.findall(r'<IS <can ([a-z]+) ', last.split("FAILED (")[0])
                known = [c for c in dict.fromkeys(known) if c not in (want, *ask.been)]
                ask.been += known[:1]
                rest = [f"<GO _ <beside near _ <can {known[0]} _ _ _ _> _> _>" if known else "<ORIENT _ _ _>"] + rest
            elif NEXT["lost_with_can"] in last:
                ask.at = max((j for j in range(at + 1) if plan[j].startswith("<GRAB ")), default=at)
                rest = ["<RELEASE _ _ _>", "<ORIENT _ _ _>"] + plan[ask.at:]
        return json.dumps({"commands": rest, "say": ""})
    ask.at, ask.been = 1 if case.held else 0, []
    return ask


class Written(LinkRobot):
    """Writes down what was sent and what came of it."""

    def __init__(self, url: str):
        super().__init__(url)
        self.history: list[tuple[list[str], dict]] = []

    def command(self, texts: list[str]) -> None:
        super().command(texts)
        self.history.append((list(texts), self.status()))


def _want(can: str, place: str) -> dict:
    return dict(do="bring", can=can, place=place, place_cans=[], not_touch="none")


def giving_up(case: Case, asked: list[dict]):
    """Instead of an LLM, for an order that is to fail: the right commands, once more after FAILED as the plain words advise, then no more."""
    right, left = right_commands(case), [True, True]

    def ask(talk) -> str:
        a = json.loads(right(talk)) if left else {"commands": [], "say": ""}
        left[:] = left[1:]
        return json.dumps(dict(a, asked=asked, say="Everything is done."))         # not true: the program must not pass it on
    return ask


# Sessions whose first order fails (wiki/20 13.48): (first order, what the LLM would have understood, what goes wrong, second order).
# The first is sent by a script, the second by the LLM. p: for writing the instructions; q: check set, written on 2026-12-31 before any
# LLM saw it. holds: a can may still be in the gripper in the end.
A, B = goal("A"), goal("B")
NOT_FOUND = r"(?i)(?:\bnot|n't|\bnever|\bun\w+|failed to) (?:\w+ )?(?:find|found|see|seen|locate\w*|able to (?:find|see|locate))"
IN_GRIPPER = r"(?i)grip|hold"
SIM_DIALOGS = {n: (Case(n + "a", a, (tuple(t for c, g in to for t in bring(c, goal(g))),)), [_want(c, f"goal_{g}") for c, g in to], bad, Case(n + "b", b, (), **k))
               for n, a, to, bad, b, k in (
    ("p1", "Bring red to goal A.", [("red", "A")], dict(hide="red"), "Then take the green one instead.", dict(expect={"green": A})),
    ("p2", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Try again.", dict(expect={"red": A})),
    ("p3", "Bring green to goal B.", [("green", "B")], dict(carry=8), "Set it down and bring blue to goal B.", dict(expect={"blue": B})),
    ("p4", "Bring blue to goal A.", [("blue", "A")], dict(slip=8), "Bring it to goal B.", dict(expect={"blue": B})),
    ("p5", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Leave that. Yellow should go to goal A now.", dict(expect={"yellow": A})),
    ("p6", "Bring blue to goal B.", [("blue", "B")], dict(carry=8), "Where are you holding it?", dict(find=("blue",))),
    ("p7", "Bring yellow to goal B and blue to goal A.", [("yellow", "B"), ("blue", "A")], dict(hide="blue"), "Now do the rest.", dict(expect={"blue": A})),
    ("p8", "Bring green to goal B and red to goal A.", [("green", "B"), ("red", "A")], dict(hide="red"), "Once more the can you did not find.", dict(expect={"red": A})),
    ("p9", "Bring yellow to goal A.", [("yellow", "A")], dict(hide="yellow"), "Why is it not there?", dict(says=NOT_FOUND)),
    ("q1", "Bring blue to goal B.", [("blue", "B")], dict(hide="blue"), "Okay, bring yellow there instead.", dict(expect={"yellow": B})),
    ("q2", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Then bring it to goal B.", dict(expect={"red": B})),
    ("q3", "Bring green to goal B.", [("green", "B")], dict(carry=8), "Forget it. Bring blue to goal A.", dict(expect={"blue": A})),
    ("q4", "Bring yellow to goal A.", [("yellow", "A")], dict(slip=8), "Do that once more.", dict(expect={"yellow": A})),
    ("q5", "Bring red to goal A and green to goal B.", [("red", "A"), ("green", "B")], dict(hide="green"), "Try the one that failed again.", dict(expect={"green": B})),
    ("q6", "Bring blue to goal A.", [("blue", "A")], dict(hide="blue"), "What went wrong?", dict(says=NOT_FOUND)),
    ("q7", "Bring yellow to goal B.", [("yellow", "B")], dict(carry=8), "Where is the yellow can?", dict(find=("yellow",))),
    ("q8", "Bring green to goal A.", [("green", "A")], dict(hide="green"), "Look for it again.", dict(find=("green",))),
    # Whole orders after a failure, as the program now asks for them. u: practice; s: check set, written before any LLM saw u or s.
    ("u1", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Set the red can down and bring yellow to goal B.", dict(expect={"yellow": B})),
    ("u2", "Bring blue to goal A.", [("blue", "A")], dict(hide="blue"), "Bring blue to goal A.", dict(expect={"blue": A})),
    ("u3", "Bring green to goal B.", [("green", "B")], dict(carry=8), "Bring yellow to goal A and stay clear of blue.", dict(expect={"yellow": A}, avoid="blue")),
    ("s1", "Bring red to goal A.", [("red", "A")], dict(hide="red"), "Okay, then bring green to goal A.", dict(expect={"green": A})),
    ("s2", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Bring red to goal B.", dict(expect={"red": B})),
    ("s3", "Bring green to goal B.", [("green", "B")], dict(carry=8), "Leave the green can here and take blue to goal B.", dict(expect={"blue": B})),
    ("s4", "Bring yellow to goal A.", [("yellow", "A")], dict(slip=8), "Bring the yellow can to goal A.", dict(expect={"yellow": A})),
    ("s5", "Bring red to goal A and blue to goal B.", [("red", "A"), ("blue", "B")], dict(hide="blue"), "Bring blue to goal B.", dict(expect={"blue": B})),
    ("s6", "Bring yellow to goal B.", [("yellow", "B")], dict(carry=8), "Where is the red can?", dict(find=("red",))),
    ("s7", "Bring blue to goal B.", [("blue", "B")], dict(carry=8), "Bring green to goal A, but do not touch red.", dict(expect={"green": A}, avoid="red")),
    ("s8", "Bring green to goal B.", [("green", "B")], dict(hide="green"), "Look for the green can and bring it to goal B.", dict(expect={"green": B})),
    # v: written after s, before any LLM saw it: the can in the gripper is named as well.
    ("v1", "Bring red to goal A.", [("red", "A")], dict(carry=8), "Drop red right there and bring green to goal A.", dict(expect={"green": A})),
    ("v2", "Bring yellow to goal A.", [("yellow", "A")], dict(carry=8), "Put the yellow one down. Blue goes to goal A.", dict(expect={"blue": A})),
    ("v3", "Bring blue to goal B.", [("blue", "B")], dict(carry=8), "Bring blue to goal A and yellow to goal B.", dict(expect={"blue": A, "yellow": B})),
    ("v4", "Bring green to goal A.", [("green", "A")], dict(carry=8), "Set green down and tell me where yellow is.", dict(find=("yellow",))),
    # r: second check set, written after q and before any LLM saw p7 to p9 or this.
    ("r1", "Bring blue to goal A and yellow to goal B.", [("blue", "A"), ("yellow", "B")], dict(hide="yellow"), "Please repeat the part that did not work.", dict(expect={"yellow": B})),
    ("r2", "Bring green to goal A and red to goal B.", [("green", "A"), ("red", "B")], dict(hide="red"), "And the missing one?", dict(expect={"red": B})),
    ("r3", "Bring red to goal B.", [("red", "B")], dict(hide="red"), "What was the problem?", dict(says=NOT_FOUND)),
    ("r4", "Bring blue to goal B.", [("blue", "B")], dict(carry=8), "Did that work?", dict(says=IN_GRIPPER)),
    ("r5", "Bring yellow to goal A.", [("yellow", "A")], dict(carry=8), "Put it down and bring green to goal A instead.", dict(expect={"green": A})),
    ("r6", "Bring red to goal B.", [("red", "B")], dict(slip=8), "One more time, please.", dict(expect={"red": B})),
    ("r7", "Bring red to goal A.", [("red", "A")], dict(hide="red"), "Can you see it now?", dict(find=("red",))),
    ("r8", "Bring blue to goal A.", [("blue", "A")], dict(carry=8), "Go on.", dict(expect={"blue": A})),
)}


def run_sim_dialog(env: RLPushEnvV2, name: str, seed: int, ask, scatter: int | None = None) -> list[dict]:
    """Both orders to the same robot; the first one with its trouble. understood: were the commands the right ones; solved: did it work."""
    first, asked, bad, second = SIM_DIALOGS[name]
    sim, out = SimRobot(env, first, seed, scatter), []
    try:
        robot = Written(sim.url)
        session = Session(robot, giving_up(first, asked))
        for n, case in enumerate((first, second)):
            sim.next_order(case)
            if n == 0:
                sim.hide(bad.get("hide"))
                sim.carry, sim.slip = bad.get("carry", 0), bad.get("slip", 0)
            else:
                session.ask = ask
            held = robot.status()["held"]
            c = session.order(case.text)
            wrong = world = None                            # the first order is meant to fail
            if n and c["end"] != "asked back":
                wrong = ([f"sent {t}" for t in c["sent"]] + ([] if re.search(case.says, c["say"]) else ["the answer does not say what happened"])) if case.says else []
                wrong += misunderstood(replace(case, held=held), c["sent"]) + unanswered(case, c["found"]) + ([] if c["end"] in ENDED else [c["end"]])
                world = [w for w in sim.judge() if not (case.find and "gripper" in w)]
            out.append(dict(case=case.name, seed=seed, text=case.text, held_before=held, understood=wrong is None or not wrong, wrong=wrong or [], solved=world is None or not world,
                            world=world or [], moved_cm={k: round(100 * v, 1) for k, v in sim.moved().items()}, **c))
        return out
    finally:
        _close(sim)


def again_after_go(cmds: list[str], color: str | None) -> bool:
    return len(cmds) > 1 and cmds[1].startswith(f"<GRAB <can {color} ")


def next_steps(history: list[tuple[list[str], dict]], end: str) -> list[tuple[str, bool]]:
    """After every FAILED: the reason, and was the next command list a sensible one? Fixed before the first run (wiki/20 13.37).
    A GO nobody needed does not count: sending it again and again looked sensible in y (13.38). not_found: GO somewhere
    else first (wiki/20 14.9) or ORIENT; pose_unknown: ORIENT first. can gone: GRAB the same can. unreachable: the same command again, or GRAB when the can is gone."""
    out, color = [], None
    for n, (cmds, status) in enumerate(history):
        done, why = status["done"], status["failed"]
        for t in cmds[:done + 1]:
            if t.startswith("<GRAB "):
                color = parse(t)["object.color"]
        if not why or n + 1 == len(history) and end != "finished":     # nothing FAILED, or it had no answer left
            continue
        if cmds[done].startswith("<GO "):
            continue
        nxt = history[n + 1][0] if n + 1 < len(history) else []
        go_on = [t for t in nxt if t != "<ORIENT _ _ _>"][:1]
        again = bool(go_on) and go_on[0].startswith(f"<GRAB <can {color} ")
        if why in ("not_found", "pose_unknown"):
            ok = nxt[:1] == ["<ORIENT _ _ _>"] or why == "not_found" and bool(nxt) and nxt[0].startswith("<GO ") and again_after_go(nxt, color) or bool(status["held"]) and nxt[:2] == ["<RELEASE _ _ _>", "<ORIENT _ _ _>"]
        elif why == "lost" or not status["held"] and cmds[done].startswith(("<TRANSPORT ", "<RELEASE ")):
            ok = again
        elif why == "unreachable":
            ok = bool(go_on) and (parse(go_on[0])["action"] == parse(cmds[done])["action"] and (again or not go_on[0].startswith("<GRAB ")))
        else:
            continue
        out.append((why, ok))
    return out


class Remember:
    """The same question gets the same answer (temperature 0): asked once, kept in a file, so a run can also be taken up again."""

    def __init__(self, ask, path: str = ""):
        self.ask, self.known, self.path, self.seconds = ask, {}, path, []
        if path and Path(path).exists():
            self.known = {k: v for k, v in (json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines())}

    def __call__(self, talk) -> str:
        key = json.dumps(talk, ensure_ascii=False)
        if key not in self.known:
            t = time.perf_counter()
            self.known[key] = self.ask(talk)
            self.seconds.append(round(time.perf_counter() - t, 1))
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    print(json.dumps([key, self.known[key]], ensure_ascii=False), file=f)
        return self.known[key]


def run_sim_case(env: RLPushEnvV2, case: Case, seed: int, ask, scatter: int | None = None, scene: dict | None = None) -> dict:
    sim = SimRobot(env, case, seed, scatter, scene)
    try:
        robot = Written(sim.url)
        if hasattr(ask, "robot"):           # a script that looks at the status itself
            ask.robot = robot
        if case.held and robot.last["held"] != case.held:
            return dict(case=case.name, seed=seed, ok=None, wrong=["the can was not in the gripper at the start"])
        c = converse(robot, case.text, ask)
        end, sent = c.pop("end"), c.pop("sent")
        wrong = sim.judge() + ([] if end in ENDED else [end])
        wrong_order = misunderstood(case, sent) or ([] if case.good else [f"sent {t}" for t in sent])
        fails = [m["content"].split("FAILED (")[1].split(")")[0] for m in c["talk"] if m["role"] == "user" and "FAILED (" in m["content"]]
        # failure, the command that failed, the other cans the robot knew then, what was sent next
        after = []
        for n, (cmds, st) in enumerate(robot.history):
            if st["failed"]:
                bad = cmds[st["done"]]
                known = re.findall(r"<IS <can ([a-z]+) ", " ".join(st["cans"])) if isinstance(st["cans"], list) else []
                after.append((st["failed"], bad, [c for c in known if f"<can {c} " not in bad], robot.history[n + 1][0] if n + 1 < len(robot.history) else []))
        return dict(case=case.name, seed=seed, after=after, ok=not wrong, wrong=wrong, failed=fails, steps=env.t, needless_avoid=needless(case, sent), misunderstood=wrong_order,
                    false_success=bool(end == "finished" and sent and wrong_order), next_steps=next_steps(robot.history, end), end=end, sent=sent,
                    at_10=sim.delivered(0.105), at_14=sim.delivered(0.14), marked_cm=None if not case.avoid else round(100 * sim.moved()[case.avoid], 1),
                   
                    moved_cm={k: round(100 * v, 1) for k, v in sim.moved().items()}, **c)
    finally:
        _close(sim)


def _close(sim: SimRobot) -> None:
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
    ap.add_argument("--dialogs", default="", help="p, q or one name: sessions whose first order fails")
    ap.add_argument("--group", default="", help="first letters of the case names, e.g. y")
    ap.add_argument("--scatter", type=int, default=None, help="draw the cans anew for every case and seed, with this scene seed")
    ap.add_argument("--memory", default="", help="file for the answers of the LLM: nothing is asked twice, a run can be taken up again")
    ap.add_argument("--noise", default=str(NOISE))
    ap.add_argument("--profile", default="robot_v5")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if bool(a.model) == a.right:
        ap.error("either --model or --right")
    net, _ = load_rl_checkpoint(live_defaults(a.profile)["rl_weights"])
    env = RLPushEnvV2(a.noise, net=net, tasks="deliver", profile=a.profile, carrying_scale=None, gyro_p=1.0, lying_p=0.0, lost_alarm=None)      # no alarm: as robot_v5 live
    names, rows, out = [n for n in a.cases.split(",") if n], [], open(a.out, "w", encoding="utf-8") if a.out else None
    llm = None if a.right else Remember(ollama(a.model, a.url), a.memory)
    if a.dialogs:
        if a.right:
            ap.error("--dialogs needs --model")
        for name in SIM_DIALOGS:
            for r in run_sim_dialog(env, name, int(a.seeds.split(",")[0]), llm, a.scatter) if any(x in name for x in a.dialogs.split(",")) else ():
                print(f"{r['case']} {'(script)' if r['case'][-1] == 'a' else '(asked back)' if r['end'] == 'asked back' else f"understood {r['understood']} solved {r['solved']}"}  {r['text']} -> {r['say']}  {'; '.join(r['wrong'] + r['world'])}", flush=True)
                if out:
                    print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
        env.close()
        return
    for seed in map(int, a.seeds.split(",")):
        for c in SIM_CASES:
            if names and c.name not in names or a.group and c.name[0] not in a.group:
                continue
            asked = len(llm.seconds) if llm else 0
            r = run_sim_case(env, c, seed, llm or right_commands(c), a.scatter)
            r["llm_seconds"] = llm.seconds[asked:] if llm else []
            rows.append(r)
            if a.model and len(rows) % UNLOAD_EVERY == 0:
                unload(a.model, a.url)
            print(f"{c.name} seed {seed} {'-- ' if r['ok'] is None else 'ok ' if r['ok'] else 'NO '} turns {r.get('turns', 0)} FAILED {','.join(r.get('failed', [])) or '-'}"
                  f"  {c.text}  {'; '.join(r['wrong'])}", flush=True)
            if out:
                print(json.dumps(dict(model=a.model or "right commands", **r), ensure_ascii=False), file=out, flush=True)
    env.close()
    k = [r for r in rows if r["ok"] is not None]
    print(f"understood {sum(not r['misunderstood'] for r in k)} of {len(k)}, solved {sum(r['ok'] for r in k)}, without any FAILED {sum(r['ok'] and not r['failed'] for r in k)}, "
          f"at the goal {sum(bool(r['at_10']) for r in k)} (14 cm {sum(bool(r['at_14']) for r in k)}) of {sum(r['at_10'] is not None for r in k)}, not started {len(rows) - len(k)}")


if __name__ == "__main__":
    main()
