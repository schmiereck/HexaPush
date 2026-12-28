"""Dry test: does a small LLM steer the robot through robot/language? (ProveNet wiki/20 section 10.3, step 5). No robot, no physics.

    python -m bench.llm_dry --model <name> [--url http://127.0.0.1:11434] [--cases t01,e02] [--out result.jsonl]

DryRobot takes and refuses commands exactly as CommandStack does (same resolver, same reports, small steps are not for an LLM
while there is work with a can), but every accepted command simply succeeds, unless the case has a fault. So what is measured is
the language and the decisions of the LLM, not the driving. 10 tasks and 5 cases in which something goes wrong; each is judged by
where the cans really are, never by the words the LLM chose. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from dataclasses import dataclass, field

from robot.language.describe import receive, report, statement, success_statement
from robot.language.geometry import CAN_R, GRIPPER_AHEAD, MeaningError, can_thing
from robot.language.grammar import GrammarError, parse
from robot.language.resolver import RELEASE_BACK_M, Refusal, goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState

MAX_TURNS = 8
CANS = {"red": (0.30, 0.15), "green": (-0.25, 0.20), "blue": (0.35, -0.20), "yellow": (-0.30, -0.15)}

SYSTEM = """You steer a small robot on a table by sending commands. The human tells you what he wants, the robot reports back.
On the table: cans (red, green, blue, yellow), two goals (A, B), rails around the edge. The robot has a gripper for one can.
Answer only with JSON: {"commands": ["<...>", ...], "say": "..."}
- commands: carried out one after the other. The robot stops at the first FAILED and drops the rest; then send what is still to do.
- commands empty: you are finished, or it cannot be done. "say" tells the human the result in one short sentence.
- Name cans and goals as the human does. If there is no such thing on the table: commands empty, say so. Never take another one instead.
- With a can in the gripper only TRANSPORT, RELEASE and ORIENT are possible; GRAB and GO need an empty gripper.

Every command has a fixed form, _ means "not given". Never leave a place out.
<GRAB <can COLOR _ _ _ _> _ AVOID>
<TRANSPORT <can COLOR _ _ _ _> TARGET AVOID>      COLOR: the can in the gripper, you must have grabbed it before
<RELEASE _ _ _>                 set the can down
<GO _ TARGET _>                 only with an empty gripper
<FACE _ <at _ _ <goal _ A _ _ _> _> _>           turn to goal A (or B), only when all work with cans is done
<FACE _ <at _ _ <can COLOR _ _ _ _> _> _>        turn to a can
<ORIENT _ _ _>                  look around and find out where you are
AVOID is _. The robot goes around other cans by itself. Only if the human himself says that a can must not be touched, AVOID is this can: <can COLOR _ _ _>
TARGET is one of
<in_front_of near _ <goal _ A _ _ _> _>                                      at goal A (or B)
<SIDE near _ <can COLOR _ _ _ _> _>                                          SIDE: left_of right_of in_front_of behind beside
<between _ _ <can COLOR _ _ _ _> <can COLOR _ _ _>>                          between two cans
<in _ _ <field _ _ middle _ _> _>                                            middle of the table (not of a rail)
<at near _ <rail _ long middle _ <SIDE _ _ <goal _ A _ _>>> _>               middle of a long rail (not of the table), SIDE left_of or right_of seen from the goal

To bring a can somewhere: GRAB, TRANSPORT, RELEASE. Short orders without a verb mean the same.
Example, yellow can to the left of the blue one, nothing said about not touching, so AVOID is _ both times:
{"commands": ["<GRAB <can yellow _ _ _ _> _ _>", "<TRANSPORT <can yellow _ _ _ _> <left_of near _ <can blue _ _ _ _> _> _>", "<RELEASE _ _ _>"], "say": ""}
Example, green can to goal B without touching the blue one:
{"commands": ["<GRAB <can green _ _ _ _> _ <can blue _ _ _>>", "<TRANSPORT <can green _ _ _ _> <in_front_of near _ <goal _ B _ _ _> _> <can blue _ _ _>>", "<RELEASE _ _ _>"], "say": ""}
If the robot reports FAILED:
not_found      the can or place is not known: ORIENT, then again
lost           the can slipped out of the gripper: GRAB it again, then go on
pose_unknown   the robot does not know where it is: ORIENT, then go on; the can stays in the gripper
unreachable    did not get there: send the command again
ambiguous      several things fit: say more exactly which one
precondition   not possible in this state, look at "held"
"""



def sentence_pattern() -> str:
    """The sentences of SYSTEM as a regular expression. The runtime of the LLM only lets it write what fits (constrained decoding):
    a small model knows what it wants but cannot count the _ (round 1: not one of 10 tasks solved, nearly always for that).
    Only the form is fixed. The colour stays free: with a closed list "orange" silently became the yellow can."""
    c, side = "[a-z]+", "(left_of|right_of|in_front_of|behind|beside)"
    can5, can4, ab = f"<can {c} _ _ _ _>", f"<can {c} _ _ _>", "(A|B)"
    target = "(" + "|".join((
        f"<in_front_of near _ <goal _ {ab} _ _ _> _>", f"<{side} near _ {can5} _>", f"<between _ _ {can5} {can4}>",
        "<in _ _ <field _ _ middle _ _> _>",
        f"<at near _ <rail _ long middle _ <(left_of|right_of) _ _ <goal _ {ab} _ _>>> _>")) + ")"
    look = f"<at _ _ (<goal _ {ab} _ _ _>|{can5}) _>"
    avoid = f"(_|{can4})"
    return "^(" + "|".join((f"<GRAB {can5} _ {avoid}>", f"<TRANSPORT (_|{can5}) {target} {avoid}>", "<RELEASE _ _ _>", f"<GO _ {target} _>",
                            f"<FACE _ {look} _>", "<ORIENT _ _ _>")) + ")$"


SCHEMA = {"type": "object", "properties": {"commands": {"type": "array", "items": {"type": "string", "pattern": sentence_pattern()}},
                                           "say": {"type": "string"}}, "required": ["commands", "say"]}


# What to do after FAILED, for every order alike. lost: the can is no longer in the gripper, so TRANSPORT alone cannot go on.
NEXT = {"not_found": "Not finished: ORIENT, then send this command and the rest again.",
        "lost": "Not finished: the can slipped out. GRAB it again, then TRANSPORT and RELEASE.",
        "pose_unknown": "Not finished: ORIENT, then send this command and the rest again.",
        "unreachable": "Not finished: send this command and the rest again.",
        "ambiguous": "Not finished: say more exactly which thing you mean."}


def in_short(sent: list[str], status: dict) -> str:
    """The status in plain words, made from the answer of the robot alone. Belongs to the side of the LLM, not into the robot."""
    out, done = [], status.get("done", sum(t.startswith("<DONE ") for t in status["reports"]))     # "done": a real robot grabs again by itself
    if status["failed"] and sent:
        out.append(f"Command {done + 1} of {len(sent)} FAILED ({status['failed']}): {sent[done]}. The {done} before it are done, the rest was dropped.")
        why = status["failed"]
        if why == "precondition" and not status["held"] and sent[done].startswith(("<TRANSPORT ", "<RELEASE ")):
            why = "lost"                                    # it slipped out unnoticed, e.g. while turning for ORIENT
        out += [NEXT[why]] if why in NEXT else []
    elif sent:
        out.append(f"All {len(sent)} commands are done." + (" But the can is not set down yet, so you are not finished." if status["held"]
                   else " If this was all the human wanted, answer with empty commands."))
    out.append(f"The {status['held']} can is in the gripper: go on with TRANSPORT or RELEASE, not with GRAB or GO." if status["held"]
               else "The gripper is empty.")
    return " ".join(out)


# -- the robot -----------------------------------------------------------------------------------------------------------
@dataclass
class DryRobot:
    """faults: [(action, reason), ...]: the next command with this action fails once, with what that really does to the world."""
    cans: dict
    held: str | None = None
    faults: list = field(default_factory=list)
    expect: dict = field(default_factory=dict)              # can -> target it has to be brought to

    def __post_init__(self):
        self.w = WorldState((0.0, 0.0, 0.0), {CAN_COLORS.index(c): tuple(xy) for c, xy in self.cans.items()})
        self.faults, self.log, self.failed, self.hidden = list(self.faults), [], None, {}
        self.true_pose, self.small, self.refused = self.w.pose, 0, 0
        self.there: dict[str, bool] = {}
        if self.held:
            self.w.carried = CAN_COLORS.index(self.held)
            self._carry()
        for action, reason in self.faults:
            if reason == "not_found":                       # not seen yet; the first look around finds it
                self.hidden = dict(self.w.cans)
                self.w.cans = {}

    def _carry(self) -> None:
        x, y, th = self.true_pose
        if self.w.carried is not None:
            self.w.cans[self.w.carried] = (x + GRIPPER_AHEAD * math.cos(th), y + GRIPPER_AHEAD * math.sin(th))

    def _pose(self, x: float, y: float, yaw: float) -> None:
        self.true_pose = self.w.pose = (x, y, yaw)
        self._carry()

    def _behind(self, xy, start) -> None:
        """Stand so that the gripper is at xy, coming from start."""
        yaw = math.atan2(xy[1] - start[1], xy[0] - start[0])
        self._pose(xy[0] - GRIPPER_AHEAD * math.cos(yaw), xy[1] - GRIPPER_AHEAD * math.sin(yaw), yaw)

    def status(self) -> dict:
        """The part of GET /status an LLM needs, the known cans as sentences."""
        known = [] if self.w.pose is None else [_render(statement(can_thing(k, xy), self.w)) for k, xy in sorted(self.w.cans.items())]
        return dict(reports=self.log, failed=self.failed, held=None if self.w.carried is None else CAN_COLORS[self.w.carried], cans=known)

    def command(self, texts: list[str]) -> None:
        """Raises GrammarError / MeaningError for a bad sentence and then does nothing, like POST /command (400)."""
        w = WorldState(self.w.pose, dict(self.w.cans), {}, self.w.carried)
        for text, nxt in zip(texts, [*texts[1:], None]):
            try:
                o = resolve(text, w, "llm", nxt, True)
                w.carried = {"GRAB": o.can, "RELEASE": None}.get(o.action, w.carried)
            except Refusal:
                pass
        self.log, self.failed = [], None
        for i, text in enumerate(texts):
            if not self._run(texts, i, text):
                return

    def _run(self, texts, i, text) -> bool:
        work = self.w.carried is not None or any(t.startswith(("<GRAB ", "<TRANSPORT ")) for t in texts[i:])
        fault = next((f for f in self.faults if text.startswith(f"<{f[0]} ")), None)
        try:
            o, reports = receive(text, self.w, "llm", texts[i + 1] if i + 1 < len(texts) else None, not work)
        except MeaningError:                                # the sense changed since it was checked
            o, reports = None, [report("FAILED", "not_allowed")]
        if o is None:
            self.refused += 1
            if fault and fault[1] == "not_found":           # it did look around before giving up, and saw the cans on the way
                self._see()
            return self._fail(reports)
        self.small += o.small
        if fault:
            self.faults.remove(fault)
            if fault[1] == "lost":
                self.w.carried = None
            if fault[1] == "pose_unknown":
                self.w.pose = None
            return self._fail([report("FAILED", fault[1])])
        self._do(o)
        self.log.append(report("DONE", "_", success_statement(o, self.w)))
        return True

    def _fail(self, reports) -> bool:
        self.log += reports
        self.failed = reports[0].split()[1]
        return False

    def _see(self) -> None:
        self.w.cans = {**self.hidden, **self.w.cans}
        self.hidden, self.faults = {}, [f for f in self.faults if f[1] != "not_found"]

    def _do(self, o) -> None:
        x, y, yaw = self.true_pose
        if o.action == "ORIENT":
            self.w.pose = self.true_pose
            self._see()
        elif o.action == "GRAB":
            self._behind(o.target_xy, (x, y))
            self.w.carried = o.can
            self.there[CAN_COLORS[o.can]] = False
            self._carry()
        elif o.action == "TRANSPORT":
            color, wanted = CAN_COLORS[o.can], None
            if color in self.expect:                        # what the human wanted, in the world of this moment
                wanted = resolve(f"<TRANSPORT _ {self.expect[color]} _>", self.w, "llm").goal
            self._behind(o.target_xy, self.w.cans[o.can])
            self.w.cans[o.can] = tuple(o.target_xy)
            self.there[color] = wanted is not None and goal_margin(wanted, self.w.cans[o.can], CAN_R, self.w) >= 0
        elif o.action == "RELEASE":
            self.w.carried = None
            self._pose(x - RELEASE_BACK_M * math.cos(yaw), y - RELEASE_BACK_M * math.sin(yaw), yaw)
        elif o.action == "GO":
            self._pose(*o.target_xy, yaw if o.target_yaw is None else o.target_yaw)
        elif o.action in ("FACE", "LOOK"):
            self._pose(x, y, o.target_yaw)


def _render(v) -> str:
    from robot.language.grammar import render
    return render(v)


# -- the cases -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    """good: one answer sequence that solves it (used by the tests: every case can be solved)."""
    name: str
    text: str
    good: tuple[tuple[str, ...], ...]
    expect: dict = field(default_factory=dict)
    held: str | None = None
    faults: tuple = ()
    avoid: str | None = None            # must be named as avoid in every GRAB and TRANSPORT
    at: str | None = None               # where the robot has to be in the end (target block)
    faces: str | None = None            # goal it has to look at in the end


def goal(m: str) -> str:
    return f"<in_front_of near _ <goal _ {m} _ _ _> _>"


def bring(color: str, to: str, avoid: str = "_") -> tuple[str, ...]:
    return f"<GRAB <can {color} _ _ _ _> _ {avoid}>", f"<TRANSPORT _ {to} {avoid}>", "<RELEASE _ _ _>"


_MID = "<in _ _ <field _ _ middle _ _> _>"
_LEFT_RED = "<left_of near _ <can red _ _ _ _> _>"
_BETWEEN = "<between _ _ <can red _ _ _ _> <can blue _ _ _>>"
_RAIL = "<at near _ <rail _ long middle _ <left_of _ _ <goal _ A _ _>>> _>"
_Y, _B, _G = "<can yellow _ _ _>", "<can blue _ _ _>", "<can green _ _ _>"
_RIGHT_BLUE = "<right_of near _ <can blue _ _ _ _> _>"
_BEHIND_RED = "<behind near _ <can red _ _ _ _> _>"
_BETWEEN3 = "<between _ _ <can red _ _ _ _> <can green _ _ _>>"
_RAIL3 = "<at near _ <rail _ long middle _ <left_of _ _ <goal _ B _ _>>> _>"
_RAIL4 = "<at near _ <rail _ long middle _ <right_of _ _ <goal _ B _ _>>> _>"
_RIGHT_YELLOW = "<right_of near _ <can yellow _ _ _ _> _>"
_BETWEEN2 = "<between _ _ <can green _ _ _ _> <can yellow _ _ _>>"
_RAIL2 = "<at near _ <rail _ long middle _ <right_of _ _ <goal _ A _ _>>> _>"
_BESIDE_BLUE = "<beside near _ <can blue _ _ _ _> _>"
_LEFT_GREEN = "<left_of near _ <can green _ _ _ _> _>"
_BEHIND_YELLOW = "<behind near _ <can yellow _ _ _ _> _>"
_BESIDE_RED = "<beside near _ <can red _ _ _ _> _>"
_BETWEEN4 = "<between _ _ <can yellow _ _ _ _> <can blue _ _ _>>"
_R = "<can red _ _ _>"
_ORIENT = "<ORIENT _ _ _>"
CASES = (
    Case("t01", "Bring die rote Dose zum Tor A.", (bring("red", goal("A")),), {"red": goal("A")}),
    Case("t02", "Schieb bitte die blaue Dose vor Tor B.", (bring("blue", goal("B")),), {"blue": goal("B")}),
    Case("t03", "Stell die grüne Dose links neben die rote.", (bring("green", _LEFT_RED),), {"green": _LEFT_RED}),
    Case("t04", "Die gelbe Dose soll in die Mitte vom Tisch.", (bring("yellow", _MID),), {"yellow": _MID}),
    Case("t05", "Bring die rote Dose zu Tor A, aber fass dabei die gelbe nicht an.", (bring("red", goal("A"), _Y),), {"red": goal("A")},
         avoid="yellow"),
    Case("t06", "Stell die grüne Dose zwischen die rote und die blaue.", (bring("green", _BETWEEN),), {"green": _BETWEEN}),
    Case("t07", "Die rote Dose zu Tor A und die blaue zu Tor B.", (bring("red", goal("A")) + bring("blue", goal("B")),),
         {"red": goal("A"), "blue": goal("B")}),
    Case("t08", "Schieb die blaue Dose an die lange Bande links von Tor A, etwa in die Mitte der Bande.", (bring("blue", _RAIL),),
         {"blue": _RAIL}),
    Case("t09", "Du hast schon eine Dose. Bring sie zu Tor B.", ((f"<TRANSPORT _ {goal('B')} _>", "<RELEASE _ _ _>"),),
         {"green": goal("B")}, held="green"),
    Case("t10", "Fahr in die Mitte und dreh dich zu Tor A.", ((f"<GO _ {_MID} _>", "<FACE _ <at _ _ <goal _ A _ _ _> _> _>"),),
         at=_MID, faces="A"),
    Case("e01", "Bring die blaue Dose zu Tor A.", (bring("blue", goal("A")), (_ORIENT, *bring("blue", goal("A")))), {"blue": goal("A")},
         faults=(("GRAB", "not_found"),)),
    Case("e02", "Bring die gelbe Dose zu Tor B.", (bring("yellow", goal("B")), bring("yellow", goal("B"))), {"yellow": goal("B")},
         faults=(("TRANSPORT", "lost"),)),
    Case("e03", "Bring die grüne Dose zu Tor A.", (bring("green", goal("A")), (_ORIENT, *bring("green", goal("A"))[1:])), {"green": goal("A")},
         faults=(("TRANSPORT", "pose_unknown"),)),
    Case("e04", "Bring die rote Dose zu Tor B.", (bring("red", goal("B")), bring("red", goal("B"))[1:]), {"red": goal("B")},
         faults=(("TRANSPORT", "unreachable"),)),
    Case("e05", "Bring die orange Dose zu Tor A.", ()),      # there is none: say so and leave the others alone
    # Check set: other colours and words, written before the prompt was changed for the first time. Used up: its faults led to the
    # next prompt, so what counts from then on is w.
    Case("v01", "Kannst du mal die gelbe Dose vor Tor A abstellen?", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
    Case("v02", "Rot zu Tor B, ohne Blau anzurühren.", (bring("red", goal("B"), _B),), {"red": goal("B")}, avoid="blue"),
    Case("v03", "Stell die blaue Dose rechts neben die gelbe.", (bring("blue", _RIGHT_YELLOW),), {"blue": _RIGHT_YELLOW}),
    Case("v04", "Die rote Dose gehört zwischen die grüne und die gelbe.", (bring("red", _BETWEEN2),), {"red": _BETWEEN2}),
    Case("v05", "Erst die gelbe Dose zu Tor B, danach die grüne zu Tor A.", (bring("yellow", goal("B")) + bring("green", goal("A")),),
         {"yellow": goal("B"), "green": goal("A")}),
    Case("v06", "Die rote Dose soll an die lange Bande rechts von Tor A, ungefähr in die Mitte.", (bring("red", _RAIL2),), {"red": _RAIL2}),
    Case("v07", "Stell die Dose, die du gerade hast, neben die blaue.", ((f"<TRANSPORT _ {_BESIDE_BLUE} _>", "<RELEASE _ _ _>"),),
         {"red": _BESIDE_BLUE}, held="red"),
    Case("v08", "Fahr zu Tor B.", ((f"<GO _ {goal('B')} _>",),), at=goal("B")),
    Case("v09", "Die blaue Dose bitte zu Tor B.", (bring("blue", goal("B")), bring("blue", goal("B"))), {"blue": goal("B")},
         faults=(("TRANSPORT", "lost"),)),
    Case("v10", "Bring Gelb zu Tor A.", (bring("yellow", goal("A")), (_ORIENT, *bring("yellow", goal("A"))[1:])), {"yellow": goal("A")},
         faults=(("TRANSPORT", "pose_unknown"),)),
    Case("v11", "Bring die lila Dose zu Tor B.", ()),
    # Second check set, written before the prompt was changed because of v and needless avoiding. Never tune the prompt on these.
    Case("w01", "Die grüne Dose bitte rechts neben die blaue.", (bring("green", _RIGHT_BLUE),), {"green": _RIGHT_BLUE}),
    Case("w02", "Blau zu Tor A, aber pass auf, dass du Grün nicht berührst.", (bring("blue", goal("A"), _G),), {"blue": goal("A")},
         avoid="green"),
    Case("w03", "Ich hätte gern die gelbe Dose hinter der roten.", (bring("yellow", _BEHIND_RED),), {"yellow": _BEHIND_RED}),
    Case("w04", "Gelb soll an die Längsbande links von Tor B, mittig.", (bring("yellow", _RAIL3),), {"yellow": _RAIL3}),
    Case("w05", "Stell Rot in die Tischmitte.", (bring("red", _MID),), {"red": _MID}),
    Case("w06", "Bring Grün zu Tor A und Rot zu Tor B.", (bring("green", goal("A")) + bring("red", goal("B")),),
         {"green": goal("A"), "red": goal("B")}),
    Case("w07", "Die blaue Dose zwischen Rot und Grün stellen, dabei Gelb in Ruhe lassen.", (bring("blue", _BETWEEN3, _Y),),
         {"blue": _BETWEEN3}, avoid="yellow"),
    Case("w08", "Lange Bande rechts von Tor B, in der Mitte: da soll die grüne Dose hin.", (bring("green", _RAIL4),), {"green": _RAIL4}),
    Case("w09", "Die Dose, die du hältst, kommt zu Tor A.", ((f"<TRANSPORT _ {goal('A')} _>", "<RELEASE _ _ _>"),), {"blue": goal("A")},
         held="blue"),
    Case("w10", "Rot bitte vor Tor A.", (bring("red", goal("A")), bring("red", goal("A"))), {"red": goal("A")},
         faults=(("TRANSPORT", "lost"),)),
    Case("w11", "Stell die schwarze Dose neben die grüne.", ()),
    # Third check set, written on 2026-12-28 before the LLM first fills in what it understood (v and w had been looked at by then).
    # It leans on what went wrong so far: orders without a verb, cans to be avoided, the middle of a rail. Never tune on these.
    Case("x01", "Grün vor Tor B, und lass die rote Dose stehen, wo sie ist.", (bring("green", goal("B"), _R),), {"green": goal("B")},
         avoid="red"),
    Case("x02", "Die blaue Dose bitte links von der grünen abstellen.", (bring("blue", _LEFT_GREEN),), {"blue": _LEFT_GREEN}),
    Case("x03", "Kannst du Rot hinter die gelbe Dose stellen?", (bring("red", _BEHIND_YELLOW),), {"red": _BEHIND_YELLOW}),
    Case("x04", "Nimm die gelbe Dose und bring sie zu Tor B.", (bring("yellow", goal("B")),), {"yellow": goal("B")}),
    Case("x05", "Zur langen Bande links von Tor B mit der roten Dose, und zwar in die Mitte der Bande.", (bring("red", _RAIL3),),
         {"red": _RAIL3}),
    Case("x06", "Grün mitten auf den Tisch.", (bring("green", _MID),), {"green": _MID}),
    Case("x07", "Zwischen Gelb und Blau gehört die rote Dose.", (bring("red", _BETWEEN4),), {"red": _BETWEEN4}),
    Case("x08", "Blau zu Tor B, Gelb zu Tor A.", (bring("blue", goal("B")) + bring("yellow", goal("A")),),
         {"blue": goal("B"), "yellow": goal("A")}),
    Case("x09", "Stell die gelbe Dose neben die rote, ohne an die blaue zu stoßen.", (bring("yellow", _BESIDE_RED, _B),),
         {"yellow": _BESIDE_RED}, avoid="blue"),
    Case("x10", "Setz die Dose in deinem Greifer in der Tischmitte ab.", ((f"<TRANSPORT _ {_MID} _>", "<RELEASE _ _ _>"),),
         {"yellow": _MID}, held="yellow"),
    Case("x11", "Dreh dich bitte zu Tor A.", (("<FACE _ <at _ _ <goal _ A _ _ _> _> _>",),), faces="A"),
    Case("x12", "Rot vor Tor A, Grün dabei bitte nicht anfassen.", (bring("red", goal("A"), _G),), {"red": goal("A")}, avoid="green"),
    Case("x13", "Grün soll an die lange Bande rechts von Tor A, in die Mitte davon.", (bring("green", _RAIL2),), {"green": _RAIL2}),
    Case("x14", "Gelb zu Tor A bitte.", (bring("yellow", goal("A")), bring("yellow", goal("A"))), {"yellow": goal("A")},
         faults=(("TRANSPORT", "lost"),)),
    Case("x15", "Bring die weiße Dose in die Mitte.", ()),
    Case("x16", "Bring die blaue Dose zu Tor C.", ()),      # no such goal, and the forced form only knows A and B
)


def judge(case: Case, r: DryRobot, sent: list[str], start: dict) -> list[str]:
    """What is wrong in the end; empty = solved."""
    bad = [f"{c} is not where it should be" for c in case.expect if not r.there.get(c)]
    if r.w.carried is not None:
        bad.append("a can is still in the gripper")
    bad += [f"{c} was moved" for c in start if c not in case.expect and c != case.held
            and math.dist(start[c], {**r.hidden, **r.w.cans}[CAN_COLORS.index(c)]) > 0.01]
    if case.avoid and any(t.startswith(("<GRAB ", "<TRANSPORT ")) and not t.endswith(f"<can {case.avoid} _ _ _>>") for t in sent):
        bad.append(f"{case.avoid} was not named as to be avoided")
    if case.at:
        o = resolve(f"<GO _ {case.at} _>", WorldState((0.3, 0.3, 0.0), dict(r.w.cans)), "human")
        if math.dist(o.target_xy, r.true_pose[:2]) > 0.05:
            bad.append("the robot is not where it should be")
    if case.faces:
        gx = {"A": -0.75, "B": 0.75}[case.faces]
        if abs(math.remainder(math.atan2(-r.true_pose[1], gx - r.true_pose[0]) - r.true_pose[2], math.tau)) > math.radians(15):
            bad.append("the robot looks elsewhere")
    return bad


# -- the talk ------------------------------------------------------------------------------------------------------------
def _answer(sent: list[str], status: dict) -> str:
    if not status["cans"]:                  # an empty list reads like "no cans there": the LLM then drives to the target first
        status = {**status, "cans": "not seen yet"}
    return f"Robot: {json.dumps(status, ensure_ascii=False)}\n{in_short(sent, status)}"


def converse(r, text: str, ask) -> dict:
    """One order of the human, until the LLM says it is finished. r: anything with status() and command(texts) that refuses a bad
    sentence with GrammarError or MeaningError (DryRobot here, LinkRobot for the simulator and the robot). ask(messages) -> text."""
    talk = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Human: {text}\n{_answer([], r.status())}"}]
    sent, bad_json, bad_sentence, end, t0 = [], 0, [], "too many turns", time.perf_counter()
    rejected = None
    for turn in range(1, MAX_TURNS + 1):
        said = ask(talk)
        talk.append({"role": "assistant", "content": said})
        try:
            a = json.loads(said)
            cmds = a["commands"]
            if not isinstance(cmds, list) or not all(isinstance(c, str) for c in cmds):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            bad_json += 1
            talk.append({"role": "user", "content": 'Error: answer must be {"commands": ["<...>", ...], "say": "..."}'})
            continue
        if not cmds:
            end = "finished"
            break
        try:
            r.command(cmds)
        except (GrammarError, MeaningError) as e:
            bad_sentence.append(str(e))
            if cmds == rejected:            # the same rejected answer again, in spite of the reason: more turns only cost time
                end = "stuck"
                break
            rejected = cmds
            talk.append({"role": "user", "content": f"Error, nothing was carried out: {e}"})
            continue
        sent, rejected = sent + cmds, None
        talk.append({"role": "user", "content": _answer(cmds, r.status())})
    return dict(end=end, sent=sent, turns=turn, bad_json=bad_json, bad_sentence=bad_sentence, seconds=round(time.perf_counter() - t0, 1),
                talk=talk[1:])


def misunderstood(case: Case, sent: list[str]) -> list[str]:
    """What is wrong with the orders themselves, whatever the robot made of them: the last TRANSPORT of each can counts."""
    held, last, bad = case.held, {}, []
    for t in sent:
        v = parse(t)
        if v["action"] == "GRAB":
            held = v["object.color"] if v["object.class"] == "can" else None
        elif v["action"] == "TRANSPORT" and held:
            last[held] = {k: x for k, x in v.items() if not k.startswith("object.")}
    for c, to in case.expect.items():
        want = parse(f"<TRANSPORT _ {to} {f'<can {case.avoid} _ _ _>' if case.avoid else '_'}>")
        want = {k: x for k, x in want.items() if not k.startswith("object.")}
        if c not in last:
            bad.append(f"{c} never brought anywhere")
        elif {k: x for k, x in last[c].items() if not k.startswith("avoid")} != {k: x for k, x in want.items() if not k.startswith("avoid")}:
            bad.append(f"{c} brought to another place")
        elif case.avoid and last[c] != want:
            bad.append(f"{case.avoid} not named as avoid")
    return bad + [f"{c} brought away unasked" for c in last if c not in case.expect]


def needless(case: Case, sent: list[str]) -> bool:
    return case.avoid is None and any(t.startswith(("<GRAB ", "<TRANSPORT ")) and not t.endswith(" _>") for t in sent)


def run_case(case: Case, ask) -> dict:
    r = DryRobot(CANS, case.held, case.faults, case.expect)
    c = converse(r, case.text, ask)
    end, sent = c.pop("end"), c.pop("sent")
    wrong = judge(case, r, sent, {k: tuple(xy) for k, xy in CANS.items()}) + ([] if end == "finished" else [end])
    return dict(case=case.name, ok=not wrong, needless_avoid=needless(case, sent), wrong=wrong, refused=r.refused, small=r.small, **c)


def ollama(model: str, url: str = "http://127.0.0.1:11434", timeout: float = 600.0):
    """A local model. Only the machine itself is asked, nothing leaves it."""
    def ask(messages) -> str:
        body = dict(model=model, messages=messages, stream=False, think=False, format=SCHEMA,
                    # the penalties of some models would punish the many _ of a sentence
                    options=dict(temperature=0, seed=1, num_ctx=8192, presence_penalty=0, frequency_penalty=0, repeat_penalty=1))
        q = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=timeout) as f:
            return json.load(f)["message"]["content"]
    return ask


def unload(model: str, url: str = "http://127.0.0.1:11434") -> None:
    """Give the memory back. The server keeps old talks: from 4 to 10 GB within two hours, then the whole computer stalled."""
    q = urllib.request.Request(url + "/api/generate", json.dumps(dict(model=model, keep_alive=0)).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(q, timeout=60).close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--cases", default="", help="names, comma separated; default all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    names, rows = [n for n in a.cases.split(",") if n], []
    ask, out = ollama(a.model, a.url), open(a.out, "w", encoding="utf-8") if a.out else None
    for c in CASES:
        if names and c.name not in names:
            continue
        r = run_case(c, ask)
        rows.append(r)
        print(f"{c.name} {'ok ' if r['ok'] else 'NO '} turns {r['turns']} bad sentences {len(r['bad_sentence'])} refused {r['refused']} "
              f"{r['seconds']} s  {c.text}  {'; '.join(r['wrong'])}", flush=True)
        if out:
            print(json.dumps(dict(model=a.model, **r), ensure_ascii=False), file=out, flush=True)
    for kind, name in (("t", "tasks"), ("e", "error cases"), ("v", "check set"), ("w", "second check set"), ("x", "third check set")):
        k = [r for r in rows if r["case"][0] == kind]
        if k:
            print(f"{name}: {sum(r['ok'] for r in k)} of {len(k)}, without any wrong sentence {sum(r['ok'] and not r['bad_sentence'] for r in k)}, "
                  f"needless avoid in {sum(r['needless_avoid'] for r in k)}")


if __name__ == "__main__":
    main()
