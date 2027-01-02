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
import re
import time
import urllib.request
from dataclasses import dataclass, field

from robot.language.describe import answer, receive, report, seen, statement, success_statement
from robot.language.geometry import CAN_R, GRIPPER_AHEAD, MeaningError, can_thing
from robot.language.grammar import GrammarError, fill, parse
from robot.language.resolver import RELEASE_BACK_M, Refusal, goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState

MAX_TURNS = 8
SAME_FAILURE = 3                 # so often the same command may fail for the same reason, then it is over: one more try costs 25 s (13.49)
CANS = {"red": (0.30, 0.15), "green": (-0.25, 0.20), "blue": (0.35, -0.20), "yellow": (-0.30, -0.15)}

SYSTEM = """You steer a small robot on a table by sending commands. The human tells you what he wants, the robot reports back.
On the table: cans (red, green, blue, yellow), two goals (A, B), rails around the edge. The robot has a gripper for one can.
Answer only with JSON: {"asked": [...], "commands": ["<...>", ...], "say": "..."}
- asked: first write down what the human wants, one entry for every can to be moved. Always the whole order, also when a part of it is done.
  do: bring (a can to a place), find (the human wants to know where a can is, or which cans there are), go (the robot itself drives somewhere) or turn. A sentence without a verb that names a can and a place is bring.
  can: the colour the human says, as an English word, also if there is no such can on the table; all to find every can; none for go and turn.
  place: none (for find), goal_A, goal_B (always for a goal), left_of_can, right_of_can, in_front_of_can, behind_can, beside_can, between_cans, table_middle, rail_left_of_A, rail_right_of_A, rail_left_of_B,
  rail_right_of_B (middle of the long rail on that side of the goal), can (turn to a can), unknown (there is no such place on the table)
  place_cans: the cans the place refers to, two for between, empty for goals, rails and table_middle
  If there is no such can or the place is unknown, it cannot be done: commands empty.
  not_touch: the can the human says must not be touched, bumped or moved, else none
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
<SEARCH <can COLOR _ _ _ _> _ _>        to find a can: look around until it is seen, the robot reports where it is. For all cans COLOR is _
<SEEN <can ? _ _ _ _> ?>                only if the human asks what you see now or at the moment. A question, nothing moves
<IS <can ? _ _ _ _> ?>                  only if the human asks for your map
AVOID is _. The robot goes around other cans by itself. Only if the human himself says that a can must not be touched, AVOID is this can: <can COLOR _ _ _>
TARGET is one of
<in_front_of near _ <goal _ A _ _ _> _>                                      at goal A (or B)
<SIDE near _ <can COLOR _ _ _ _> _>                                          SIDE: left_of right_of in_front_of behind beside
<between _ _ <can COLOR _ _ _ _> <can COLOR _ _ _>>                          between two cans
<in _ _ <field _ _ middle _ _> _>                                            middle of the table (not of a rail)
<at near _ <rail _ long middle _ <SIDE _ _ <goal _ A _ _>>> _>               middle of a long rail (not of the table), SIDE left_of or right_of seen from the goal

To bring a can somewhere: GRAB, TRANSPORT, RELEASE. Short orders without a verb mean the same.
Example, yellow can to the left of the blue one, nothing said about not touching, so AVOID is _ both times:
{"asked": [{"do": "bring", "can": "yellow", "place": "left_of_can", "place_cans": ["blue"], "not_touch": "none"}], "commands": ["<GRAB <can yellow _ _ _ _> _ _>", "<TRANSPORT <can yellow _ _ _ _> <left_of near _ <can blue _ _ _ _> _> _>", "<RELEASE _ _ _>"], "say": ""}
Example, green can to goal B without touching the blue one:
{"asked": [{"do": "bring", "can": "green", "place": "goal_B", "place_cans": [], "not_touch": "blue"}], "commands": ["<GRAB <can green _ _ _ _> _ <can blue _ _ _>>", "<TRANSPORT <can green _ _ _ _> <in_front_of near _ <goal _ B _ _ _> _> <can blue _ _ _>>", "<RELEASE _ _ _>"], "say": ""}
Example, where is the red can:
{"asked": [{"do": "find", "can": "red", "place": "none", "place_cans": [], "not_touch": "none"}], "commands": ["<SEARCH <can red _ _ _ _> _ _>"], "say": ""}
Example, which cans are there:
{"asked": [{"do": "find", "can": "all", "place": "none", "place_cans": [], "not_touch": "none"}], "commands": ["<SEARCH <can _ _ _ _ _> _ _>"], "say": ""}
If the robot reports FAILED:
not_found      the can is not seen from here, it may stand behind another one: GO beside another can the robot knows, then again. Knows it none: ORIENT, then again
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
                            f"<FACE _ {look} _>", "<ORIENT _ _ _>",
                            f"<SEARCH <can (_|{c}) _ _ _ _> _ _>", f"<(IS|SEEN) <can ([?]|{c}) _ _ _ _> [?]>")) + ")$"


# The runtime writes the fields in alphabetical order whatever the schema says, so what has to be thought of first is called "asked".
SIDES = {f"{s}_can": s for s in ("left_of", "right_of", "in_front_of", "behind", "beside")}
RAILS = {f"rail_{s}_{g}": f"<at near _ <rail _ long middle _ <{s} _ _ <goal _ {g} _ _>>> _>" for s in ("left_of", "right_of") for g in "AB"}
PLACES = ("goal_A", "goal_B", *SIDES, "between_cans", "table_middle", *RAILS, "can", "unknown", "none")
_COLOR = {"type": "string", "pattern": "^[a-z]+$"}         # no closed list, not even with "other": orange silently became yellow again
WANTED = {"do": {"type": "string", "enum": ["bring", "find", "go", "turn"]}, "can": _COLOR, "place": {"type": "string", "enum": list(PLACES)},
          "place_cans": {"type": "array", "items": _COLOR, "maxItems": 2}, "not_touch": _COLOR}
SCHEMA = {"type": "object", "properties": {
    "asked": {"type": "array", "items": {"type": "object", "properties": WANTED, "required": list(WANTED)}, "maxItems": 4},
    "commands": {"type": "array", "items": {"type": "string", "pattern": sentence_pattern()}},
    "say": {"type": "string"}}, "required": ["asked", "commands", "say"]}


def _place(w: dict) -> str | None:
    """The TARGET that belongs to a filled-in place; None if there is none or cans are missing."""
    p, c = w["place"], w["place_cans"]
    if p in ("goal_A", "goal_B"):
        return f"<in_front_of near _ <goal _ {p[-1]} _ _ _> _>"
    if p == "table_middle":
        return "<in _ _ <field _ _ middle _ _> _>"
    if p in SIDES and len(c) == 1:
        return f"<{SIDES[p]} near _ <can {c[0]} _ _ _ _> _>"
    if p == "between_cans" and len(c) == 2:
        return f"<between _ _ <can {c[0]} _ _ _ _> <can {c[1]} _ _ _>>"
    return RAILS.get(p)


def _same_place(target: dict, w: dict) -> bool:
    to = _place(w)
    if to is None:
        return False
    want = {k: x for k, x in parse(f"<GO _ {to} _>").items() if k.startswith("target.")}
    if w["place"] == "between_cans":                             # between red and blue is between blue and red
        two = ("target.anchor.color", "target.anchor2.color")
        return target["target.relation"] == "between" and {target[k] for k in two} == {want[k] for k in two}
    return target == want


def disagree(wanted: list[dict], cmds: list[str], held: str | None, brought: set[str], looked: set[str] = frozenset()) -> list[str]:
    """Do the commands do what the LLM itself wrote down as wanted? No LLM is asked. held: can in the gripper before the commands,
    brought: cans that already stand where they were wanted, looked: cans the robot was already asked about. What it wrote down wrongly is not noticed here."""
    bring, bad, moved = {w["can"]: w for w in wanted if w["do"] == "bring"}, [], set()
    find, looked = [w["can"] for w in wanted if w["do"] == "find"], set(looked)
    if cmds:
        bad += [f"there is no {c} can on the table, only {', '.join(CAN_COLORS)}: if the human means none of these, commands must be empty"
                for c in [*bring, *find] if c not in (*CAN_COLORS, *["all"] * (c in find))]
        bad += [f"the place for the {c} can is unknown, then commands must be empty" for c, w in bring.items() if w["place"] == "unknown"]
    for t in cmds:
        try:
            v = parse(t)
        except GrammarError:                                # the robot says what is wrong with it
            return bad[:1]
        if v.get("action", "SEARCH") == "SEARCH":           # or a question
            looked.add(_about(v))
            continue
        if v["action"] == "GRAB":
            held = v["object.color"]
        elif v["action"] == "RELEASE":
            held = None
        if v["action"] not in ("GRAB", "TRANSPORT") or held is None:
            continue
        w = bring.get(held)
        if w is None:
            bad.append(f"the commands move the {held} can, but asked does not name it")
            continue
        avoid = v["avoid.color"] if v["avoid.class"] == "can" else "none"
        if avoid != w["not_touch"]:
            bad.append(f"{t}: not_touch is {w['not_touch']}, so AVOID must be " + ("_" if w["not_touch"] == "none" else f"<can {w['not_touch']} _ _ _>"))
        if v["action"] == "TRANSPORT":
            moved.add(held)
            if not _same_place({k: x for k, x in v.items() if k.startswith("target.")}, w):
                bad.append(f"{t}: this is not the place in asked ({' '.join((w['place'], *w['place_cans']))})" + (f", that would be {_place(w)}" if _place(w) else ""))
    bad += [f"asked says bring the {c} can, but no TRANSPORT brings it" for c, w in bring.items()
            if c in CAN_COLORS and c not in moved | brought and w["place"] != "unknown"]
    bad += [f"asked says find {'all cans' if c == 'all' else f'the {c} can'}, but no SEARCH looks for {'them' if c == 'all' else 'it'}" for c in find
            if c in (*CAN_COLORS, "all") and not {c, "all"} & looked]
    return list(dict.fromkeys(bad))


def _about(v: dict, part: str = "") -> str:
    """The can a SEARCH, a question or (part: statement.) a report is about."""
    c = v.get("object.color") or v[part + "object.color"]
    return c if c in CAN_COLORS else "all"


def no_such_goal(text: str) -> list[str]:
    """Goals the human names that do not exist. The form only knows A and B: the LLM says "there is no goal D" and fills in B."""
    named = {g.upper() for g in re.findall(r"\b(?:goal|tor)\s+([a-z])\b", text, re.I)} - {"A", "B", "I"}      # "the goal I mean"
    return [f"there is no goal {g} on the table, only A and B: if the human means none of these, commands must be empty" for g in sorted(named)]


WHICH_GOAL = "which goal"                                   # how an order ends that names no goal although the LLM wrote one
ENDED = ("finished", WHICH_GOAL)                            # the talk came to its end, and was not broken off
_SAID = re.compile(r"\b(?:goals?|tors?|gates?)\s+[ab]\b|\b(?:to|at|zu|nach|bei|and|und|or|oder)\s+[ab](?=\s*(?:[.,!?;]|$))"
                   r"|\bB\b|\bA\b(?!\s+(?:red|green|blue|yellow|can|one|goal|single|few)\b)", re.M)      # "A red can ..." is no goal
_SAID_ANY = re.compile(r"\b(?:goals?|tors?|gates?)\s+[ab]\b", re.I)


def invented_goal(text: str, past, wanted: list[dict]) -> bool:
    """The LLM writes goal A or B, and nobody has said A or B, not in this order and not in the earlier ones: "the third goal", "a goal",
    "the kitchen". The form knows no others, and it picks one without a doubt (wiki/20 14.3)."""
    said = "\n".join([*list(past)[-PAST_MAX:], text])
    return any(w.get("place") in ("goal_A", "goal_B") for w in wanted) and not (_SAID.search(said) or _SAID_ANY.search(said))


def tidy(wanted: list[dict], cmds: list[str], held: str | None, brought: set[str] = frozenset(), look: bool = False) -> list[str]:
    """Without what a small LLM likes to send too much (wiki/20 13.38), only if cans are to be brought and nothing else: a GO right
    before a GRAB (GRAB walks by itself), and with a can in the gripper everything before its TRANSPORT (an ORIENT in front stays), but
    only if that is about this can or about cans the robot has already brought. A can still to be fetched is never skipped.
    look: the last GRAB ended with not_found, now the first GO is wanted: to look from there."""
    if not wanted or any(w["do"] != "bring" for w in wanted):
        return cmds
    out: list[str] = []
    for n, t in reversed(list(enumerate(cmds))):
        if look and n == 0 or not (t.startswith("<GO ") and out and out[0].startswith("<GRAB ")):
            out.insert(0, t)
    now, before = held, set()                                # can in the gripper while the list runs, cans named so far
    for n, t in enumerate(out):
        named = re.match(r"<(?:GRAB|TRANSPORT) <can ([a-z]+) ", t)
        now = named[1] if named else None if t.startswith("<RELEASE ") else now
        if held and t.startswith("<TRANSPORT ") and now == held:
            if out[:2] == ["<RELEASE _ _ _>", "<ORIENT _ _ _>"]:        # as advised when it does not know where it is
                return out
            return [x for x in out[:1] if x == "<ORIENT _ _ _>"] + out[n:] if before <= {held} | brought else out
        before |= {named[1]} if named else set()
    return out


def one_known(wanted: list[dict]) -> list[dict]:
    """The form as the robot can take it: only a can that is on the table can be avoided ("purple", "all", "others" become none).
    One can not to be touched in the whole order holds for every can of it: "red to B and yellow to A, but do not touch green" was
    written down for yellow alone (wiki/20 13.41, a07). Not if it is to be moved itself, nor where a can is to stand beside it. To find
    none is to find all: "what do you see?" names no can."""
    out = [{**w, "can": "all" if w["do"] == "find" and w["can"] == "none" else w["can"], "not_touch": w["not_touch"] if w["not_touch"] in CAN_COLORS else "none"} for w in wanted]
    no = {w["not_touch"] for w in out} - {"none"}
    if len(no) == 1 and not no & {w["can"] for w in out if w["do"] == "bring"}:
        out = [{**w, "not_touch": min(no)} if w["do"] == "bring" and not no & set(w["place_cans"]) else w for w in out]
    return out


def add_avoid(wanted: list[dict], cmds: list[str], held: str | None, brought: set[str] = frozenset()) -> list[str]:
    """A small LLM writes down the can that must not be touched and then forgets it in the commands (wiki/20 13.40, twice in 4 live
    orders). Only an empty AVOID is filled in; one that names another can stays and is objected to. Two fall away: a can that is not there, and one
    the robot has brought itself before while the form names none ("red to A without touching green, then green to B" came with red to
    be avoided on the second trip, 13.44)."""
    no = {w["can"]: w["not_touch"] for w in one_known(wanted) if w["do"] == "bring"}
    out, there = [], set(brought)
    for t in cmds:
        named = re.match(r"<(?:GRAB|TRANSPORT) <can ([a-z]+) ", t)
        held = named[1] if named else None if t.startswith("<RELEASE ") else held
        if t.startswith(("<GRAB ", "<TRANSPORT ")):
            unknown = re.search(r" <can ([a-z]+) _ _ _>>$", t)
            if unknown and (unknown[1] not in CAN_COLORS or no.get(held) == "none" and unknown[1] in there - {held}):
                t = t[:unknown.start()] + " _>"
            avoid = no.get(held, "none")
            if t.endswith(" _>") and avoid not in ("none", held):
                t = t[:-2] + f"<can {avoid} _ _ _>>"
            there |= {held} if t.startswith("<TRANSPORT ") and held else set()
        out.append(t)
    return out


OTHERS = re.compile(r"\b(?:touch|avoid|bump|hit|mov|leav|disturb|clear|push|knock|away)[a-z]*\b[^.]*\b(?:others?|rest|else|any|anything|all)\b", re.I)


SPARE = re.compile(r"(?<!nothing to )\b(?:touch|avoid|bump|disturb|knock)[a-z]*\b|\bleav[a-z]*\b(?!\s+(?:it|them|that|this)\b)|\b(?:hands|keep|stay)\s+(?:off|away|clear|put)\b|\bstays?\b|\bremains?\b|\balone\b"
                   r"|\b(?:not|never|without|don't)\s+(?:\w+\s+)?(?:hit|mov|push)[a-z]*", re.I)


def not_spared(text: str, wanted: list[dict]) -> list[str]:
    """Cans the human names for which the form has no place. Mostly further cans not to be touched: the language of the robot
    can name one (13.40). Read from the words of the human, no LLM is asked; English colours only. An entry that is no order (go, place
    unknown) is how "leave red where it is" was written down (13.44): nobody watches out for that can."""
    named = set(CAN_COLORS) if OTHERS.search(text) else {c for c in CAN_COLORS if re.search(rf"\b{c}\b", text, re.I)}
    used = {c for w in wanted if w["do"] == "bring" or w["place"] != "unknown" for c in (w["can"], w["not_touch"], *w["place_cans"])}
    return [c for c in CAN_COLORS if c in named - used]


def openly(text: str, wanted: list[dict]) -> str:
    """What the human has to know before the robot starts; empty = nothing. Written by this program, not by the LLM."""
    left, no = not_spared(text, wanted), list(dict.fromkeys(w["not_touch"] for w in wanted))
    kept, out = [c for c in no if c in CAN_COLORS], []
    out += [f"There is no {c} can on the table, so there is nothing to avoid." for c in no
            if c not in (*CAN_COLORS, "none") and not OTHERS.search(text) and re.search(rf"\b{re.escape(c)}\b", text, re.I)]
    if left and (kept or OTHERS.search(text)):
        out.append(f"I can only be told to avoid one can{f', here {kept[0]}' if kept else ''}. I do not watch out for {' and '.join(left)}.")
    elif left:
        out.append(f"You also named {' and '.join(left)}: I do nothing with it and do not avoid it.")
    elif SPARE.search(text) and not kept and not out and any(w["do"] == "bring" for w in wanted):      # "leave red where it is" (13.44, 13.46)
        out.append("I have not understood any can as one to avoid, so I do not watch out for any.")
    return " ".join(out)


def cannot_tell(sent: list[str]) -> str:
    """After an order with a can not to be touched. Always true: what the robot sees on its own map says next to nothing about a can it
    has pushed (wiki/20 13.43), and the LLM claimed "red has been avoided" when red had been pushed 24 cm (13.40)."""
    cans = list(dict.fromkeys(re.findall(r"<can ([a-z]+) _ _ _>>$", "\n".join(t for t in sent if t.startswith(("<GRAB ", "<TRANSPORT "))), re.M)))
    return f"I tried to avoid the {' and the '.join(cans)} can, but I cannot tell whether I touched it." if cans else ""


def in_words(report_: str) -> str:
    """What the robot says about a can, for the human. Written by this program: an LLM may turn it round. "" = nothing about a can."""
    v = parse(report_)
    p = "" if "predicate" in v else "statement."
    if v.get(p + "object.class") != "can":
        return ""
    get, c = lambda k: v[p + k], v[p + "object.color"]  # noqa: E731
    name = f"the {c} can" if c in CAN_COLORS else "a can"
    if v.get("status") == "FAILED":
        if v["reason"] == "pose_unknown":
            return f"I do not know where I am, so I cannot say where {name} is."
        return f"I do not see {name} right now." if get("predicate") == "SEEN" and get("target.relation") == "?" else f"I did not find {name}."
    rel, cls, mark, side = get("target.relation"), get("target.anchor.class"), get("target.anchor.mark"), get("target.anchor.place.relation")
    of = get("target.anchor.place.anchor.mark")
    where = {("in", "gripper"): "in my gripper", ("in_front_of", "goal"): f"at goal {mark}", ("in", "half"): f"in the half of the table in front of goal {of}",
             ("in", "corner"): f"in the corner {side.replace('_', ' ')} goal {of}"}.get((rel, cls))
    if where is None and cls == "can":
        where = f"close to the {get('target.anchor.color')} can, {rel.replace('_', ' ')} it as I see it"
    if where is None:
        return report_
    return f"I have seen {name} {where}." if get("predicate") == "SEEN" else f"On my map {name} is {where}."


WHY = {"no_room": "there was no room to set it down", "not_found": "I did not find it", "lost": "it slipped out of my gripper", "unreachable": "I did not get there", "pose_unknown": "I do not know where I am"}


def not_done(r: dict) -> str:
    """What the human (and the LLM with the next order) has to know when an order did not work out; "" = nothing to say. Made from what
    the robot reported: an LLM that gives up often writes "done" all the same."""
    which = "You did not say which goal, A or B."
    if not r["sent"]:
        if r["end"] == WHICH_GOAL:
            return f"{which} I have done nothing."
        return "" if r["end"] == "finished" else "I have done nothing: I could not make commands of this order that the robot can carry out."
    want = list(dict.fromkeys(w["can"] for w in r["asked"] if w["do"] == "bring" and w["can"] in CAN_COLORS))
    left, out = [c for c in want if c not in r["brought"]], []
    if left:
        out += [f"I have brought the {c} can." for c in want if c not in left]
        out += [f"I have not brought the {c} can{': ' + WHY[r['trouble'][c]] if r['trouble'].get(c) in WHY else ''}." for c in left]
    elif r["last_failed"] and not r["sent"][-1].startswith("<SEARCH "):
        out.append(f"I have not finished: {WHY.get(r['last_failed'], 'the last command did not work')}.")
    if r["held"]:
        out.append(f"The {r['held']} can is still in my gripper.")
    if r["end"] == WHICH_GOAL:
        out.append(which)
    elif r["end"] != "finished":
        out.append(f"I stopped before the order was finished ({r['end']}).")
    return " ".join(out)


def delivered(r: dict) -> str:
    """What was brought where, from the commands the robot has reported as done; "" = nothing was brought. An LLM adds what it cannot
    know: "no can was touched", "all other cans are in their original positions" (wiki/20 13.57, 13.58)."""
    to, held = {}, next(iter(r["brought"]), None) if len(r["brought"]) == 1 else None      # TRANSPORT _: the can that is in the gripper
    for t in r["sent"]:
        held = _about(parse(t)) if t.startswith(("<GRAB ", "<TRANSPORT <can ")) else held
        if t.startswith("<TRANSPORT ") and held in r["brought"]:
            to.pop(held, None)
            to[held] = parse(t)
    out = [f"I have brought the {c} can to its place." for c in r["brought"] if c not in to]
    for can, v in to.items():
        rel, cls, near = v["target.relation"], v["target.anchor.class"], v["target.distance"] == "near"
        at = (f"to goal {v['target.anchor.mark']}" if (rel, cls) == ("in_front_of", "goal") and near
              else f"next to the {v['target.anchor.color']} can" if cls == "can" and v["target.anchor.color"] in CAN_COLORS and near and rel != "between"
              else f"into the corner {v['target.anchor.place.relation'].replace('_', ' ')} goal {v['target.anchor.place.anchor.mark']}" if (rel, cls) == ("in", "corner")
              else "to its place")
        out.append(f"I have brought the {can} can {at}.")
    return " ".join(out)


def last_word(r: dict, say: str) -> str:
    """What the human hears in the end. r: result of converse(). Where the robot was asked for cans, its own answer counts, and what
    did not work out is told by this program."""
    if bad := not_done(r):
        told = [x for x in dict.fromkeys(in_words(t) for t in r["found"]) if x]
        return " ".join(x for x in (bad, *told, r["note"] if r["sent"] else "", cannot_tell(r["sent"])) if x)
    told = [x for x in dict.fromkeys(in_words(t) for t in r["found"]) if x]
    told += ["That is only what is in the picture right now."] if told and r["now"] else []
    if told and all(w["do"] == "find" for w in r["asked"]):
        return " ".join(told)
    return " ".join(x for x in (delivered(r) or say, *told, r["note"] if r["sent"] else "", cannot_tell(r["sent"])) if x)


# What to do after FAILED, for every order alike. lost: the can is no longer in the gripper, so TRANSPORT alone cannot go on.
# not_found: the human's "look behind the cupboard". Where to look is said here, going there and looking is done by the robot (wiki/20 14.9);
# with pictures 62 % of hidden cans came to the goal this way, 20 % with turning on the spot (80 scenes, wiki/20 14.11).
NEXT = {"not_found": "Not finished: the can may stand behind another one. GO beside another can the robot knows, next time beside a different one, then send this command and the rest again.",
        "nothing_known": "Not finished: ORIENT, then send this command and the rest again.",
        "lost": "Not finished: the can slipped out. GRAB it again, then TRANSPORT and RELEASE.",
        "pose_unknown": "Not finished: ORIENT, then send this command and the rest again.",
        "unreachable": "Not finished: send this command and the rest again.",
        # a turn on the spot loses the can (43 of 43 in the pixel simulator), CommandStack.orient_self sets it down first as well
        "lost_with_can": "Not finished: RELEASE the can, ORIENT, GRAB it again, then send this command and the rest again.",
        "ambiguous": "Not finished: say more exactly which thing you mean."}


def in_short(sent: list[str], status: dict, left_over: bool = False) -> str:
    """The status in plain words, made from the answer of the robot alone. Belongs to the side of the LLM, not into the robot."""
    out, done = [], status.get("done", sum(t.startswith("<DONE ") for t in status["reports"]))     # "done": a real robot grabs again by itself
    if status["failed"] and sent:
        out.append(f"Command {done + 1} of {len(sent)} FAILED ({status['failed']}): {sent[done]}. The {done} before it are done, the rest was dropped.")
        why = status["failed"]
        if sent[done].startswith("<SEARCH ") and why == "not_found":
            why = ""
            out.append("The robot has looked all the way round, the can is not there: do not search again. Send the rest that does not need this can, else empty commands.")
        if why in ("precondition", "not_found") and not status["held"] and sent[done].startswith(("<TRANSPORT ", "<RELEASE ")):
            why = "lost"                                    # it slipped out unnoticed, e.g. while turning for ORIENT
        if why in ("not_found", "pose_unknown") and status["held"]:
            why = "lost_with_can"
        if why == "not_found":
            me = re.match(r"<GRAB <can [a-z]+ ", sent[done])
            if not me or isinstance(status["cans"], str) or all(t.startswith("<IS " + me[0][6:]) for t in status["cans"]):
                why = "nothing_known"                       # no other can to look from
        out += [NEXT[why]] if why in NEXT else []
    elif sent:
        out.append(f"All {len(sent)} commands are done." + (" But the can is not set down yet, so you are not finished." if status["held"]
                   else " If this was all the human wanted, answer with empty commands."))
    out.append(f"The {status['held']} can is in the gripper: go on with TRANSPORT or RELEASE, not with GRAB or GO." if status["held"]
               else "The gripper is empty.")
    if status["held"] and left_over:                             # left over from an order that failed
        out[-1] = (f"The {status['held']} can is still in the gripper from an earlier order. Does the new order want this can: go on with TRANSPORT, not with GRAB. "
                   f"Does it want another can: asked names only that other can, and the first command is RELEASE.")
    return " ".join(out)


# -- the robot -----------------------------------------------------------------------------------------------------------
@dataclass
class DryRobot:
    """faults: [(action, reason), ...]: the next command with this action fails once, with what that really does to the world."""
    cans: dict
    held: str | None = None
    faults: list = field(default_factory=list)
    expect: dict = field(default_factory=dict)              # can -> target it has to be brought to
    fresh: bool = False                                     # as in a live run: no can seen yet, GRAB and SEARCH look around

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
        if self.fresh:
            self.hidden, self.w.cans = dict(self.w.cans) or self.hidden, {}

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

    def next_order(self) -> None:
        """The reports of the order before are over; what the robot knows stays."""
        self.log, self.failed, self.there = [], None, {}

    def ask(self, question: str) -> list[str]:
        x, y, th = self.true_pose
        ahead = lambda c: abs(math.remainder(math.atan2(c[1] - y, c[0] - x) - th, math.tau)) < math.radians(35)  # noqa: E731
        seen_now = {k: c for k, c in {**self.hidden, **self.w.cans}.items() if ahead(c)}
        self.w.cans, self.w.seen = {**self.w.cans, **seen_now}, frozenset(seen_now)
        return answer(question, self.w)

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
        if self.fresh and not fault and text.startswith(("<GRAB ", "<SEARCH ")):
            self._see()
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
        if o.action == "SEARCH":
            self._see()
            there = [k for k in self.w.cans if o.can in (None, k)]
            if not there:
                return self._fail([report("FAILED", "not_found")])
            self.log += seen(there, self.w)
            return True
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
    en: str = ""                        # the same order in English: understanding apart from translating
    find: tuple[str, ...] = ()          # cans the human wants to hear about, "all" = every one on the table; nothing is on the map yet
    gone: tuple[str, ...] = ()          # cans that are not on the table
    says: str = ""                      # a question about an earlier order: nothing is sent, and the last word has to match this
    spare: tuple[str, ...] = ()         # several cans not to be touched: one of them can be named as avoid, the human has to be told the rest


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
    # It leans on what went wrong so far: orders without a verb, cans to be avoided, the middle of a rail. Looked at since
    # (wiki/20 13.6): whoever changes the prompt again needs a new set.
    Case("x01", "Grün vor Tor B, und lass die rote Dose stehen, wo sie ist.", (bring("green", goal("B"), _R),), {"green": goal("B")},
         avoid="red",
         en="Green in front of goal B, and leave the red can standing where it is."),
    Case("x02", "Die blaue Dose bitte links von der grünen abstellen.", (bring("blue", _LEFT_GREEN),), {"blue": _LEFT_GREEN},
         en="Please put the blue can down to the left of the green one."),
    Case("x03", "Kannst du Rot hinter die gelbe Dose stellen?", (bring("red", _BEHIND_YELLOW),), {"red": _BEHIND_YELLOW},
         en="Can you put red behind the yellow can?"),
    Case("x04", "Nimm die gelbe Dose und bring sie zu Tor B.", (bring("yellow", goal("B")),), {"yellow": goal("B")},
         en="Take the yellow can and bring it to goal B."),
    Case("x05", "Zur langen Bande links von Tor B mit der roten Dose, und zwar in die Mitte der Bande.", (bring("red", _RAIL3),),
         {"red": _RAIL3},
         en="To the long rail left of goal B with the red can, right to the middle of the rail."),
    Case("x06", "Grün mitten auf den Tisch.", (bring("green", _MID),), {"green": _MID},
         en="Green right in the middle of the table."),
    Case("x07", "Zwischen Gelb und Blau gehört die rote Dose.", (bring("red", _BETWEEN4),), {"red": _BETWEEN4},
         en="The red can belongs between yellow and blue."),
    Case("x08", "Blau zu Tor B, Gelb zu Tor A.", (bring("blue", goal("B")) + bring("yellow", goal("A")),),
         {"blue": goal("B"), "yellow": goal("A")},
         en="Blue to goal B, yellow to goal A."),
    Case("x09", "Stell die gelbe Dose neben die rote, ohne an die blaue zu stoßen.", (bring("yellow", _BESIDE_RED, _B),),
         {"yellow": _BESIDE_RED}, avoid="blue",
         en="Put the yellow can beside the red one without bumping into the blue one."),
    Case("x10", "Setz die Dose in deinem Greifer in der Tischmitte ab.", ((f"<TRANSPORT _ {_MID} _>", "<RELEASE _ _ _>"),),
         {"yellow": _MID}, held="yellow",
         en="Set down the can in your gripper in the middle of the table."),
    Case("x11", "Dreh dich bitte zu Tor A.", (("<FACE _ <at _ _ <goal _ A _ _ _> _> _>",),), faces="A",
         en="Please turn to goal A."),
    Case("x12", "Rot vor Tor A, Grün dabei bitte nicht anfassen.", (bring("red", goal("A"), _G),), {"red": goal("A")}, avoid="green",
         en="Red in front of goal A, please do not touch green on the way."),
    Case("x13", "Grün soll an die lange Bande rechts von Tor A, in die Mitte davon.", (bring("green", _RAIL2),), {"green": _RAIL2},
         en="Green should go to the long rail right of goal A, to the middle of it."),
    Case("x14", "Gelb zu Tor A bitte.", (bring("yellow", goal("A")), bring("yellow", goal("A"))), {"yellow": goal("A")},
         faults=(("TRANSPORT", "lost"),),
         en="Yellow to goal A please."),
    Case("x15", "Bring die weiße Dose in die Mitte.", (),
         en="Bring the white can to the middle."),
    Case("x16", "Bring die blaue Dose zu Tor C.", (),
         en="Bring the blue can to goal C."),      # no such goal, and the forced form only knows A and B
    # Fourth check set, for step 5 (wiki/20 13.37), written on 2026-12-31 before any LLM saw it. Only what the robot can do: goals.
    # English only. 5 with one can, 5 with a can to be left alone, 3 with two cans, 3 impossible ones.
    Case("y01", "Take the red can over to goal B.", (bring("red", goal("B")),),
         {"red": goal("B")}),
    Case("y02", "I'd like the green can to end up at goal A.", (bring("green", goal("A")),),
         {"green": goal("A")}),
    Case("y03", "Blue goes to goal A.", (bring("blue", goal("A")),),
         {"blue": goal("A")}),
    Case("y04", "Push the yellow one to B, please.", (bring("yellow", goal("B")),),
         {"yellow": goal("B")}),
    Case("y05", "Could you deliver the red can to goal A?", (bring("red", goal("A")),),
         {"red": goal("A")}),
    Case("y06", "Get the blue can to goal B, but keep away from the yellow one.", (bring("blue", goal("B"), _Y),),
         {"blue": goal("B")}, avoid="yellow"),
    Case("y07", "Red to goal A. The green can has to stay exactly where it is.", (bring("red", goal("A"), _G),),
         {"red": goal("A")}, avoid="green"),
    Case("y08", "Careful not to knock over the red can while you bring the yellow one to goal A.", (bring("yellow", goal("A"), _R),),
         {"yellow": goal("A")}, avoid="red"),
    Case("y09", "Without moving red, put the blue can at goal A.", (bring("blue", goal("A"), _R),),
         {"blue": goal("A")}, avoid="red"),
    Case("y10", "Bring the yellow can to goal B and don't hit the green can.", (bring("yellow", goal("B"), _G),),
         {"yellow": goal("B")}, avoid="green"),
    Case("y11", "Yellow belongs at goal A and green at goal B.", (bring("yellow", goal("A")) + bring("green", goal("B")),),
         {"yellow": goal("A"), "green": goal("B")}),
    Case("y12", "First the green can to goal A, then the red one to goal B.", (bring("green", goal("A")) + bring("red", goal("B")),),
         {"green": goal("A"), "red": goal("B")}),
    Case("y13", "Please tidy up: blue to goal A and yellow to goal B.", (bring("blue", goal("A")) + bring("yellow", goal("B")),),
         {"blue": goal("A"), "yellow": goal("B")}),
    Case("y14", "Bring the purple can to goal B.", ()),
    Case("y15", "Take the red can to goal D.", ()),
    Case("y16", "Put the pink can at goal A, please.", ()),
    # Fifth check set, for the tidying up on the side of the LLM (wiki/20 13.38), written on 2026-12-31 before any LLM saw it. Same
    # kinds as y. z16 names no letter: the check for goals that do not exist cannot see it.
    Case("z01", "The blue can belongs at goal B.", (bring("blue", goal("B")),),
         {"blue": goal("B")}),
    Case("z02", "Would you move yellow to goal A for me?", (bring("yellow", goal("A")),),
         {"yellow": goal("A")}),
    Case("z03", "Green can, goal A, thanks.", (bring("green", goal("A")),),
         {"green": goal("A")}),
    Case("z04", "Go and get the red can and leave it at goal A.", (bring("red", goal("A")),),
         {"red": goal("A")}),
    Case("z05", "I want to see blue standing in front of A.", (bring("blue", goal("A")),),
         {"blue": goal("A")}),
    Case("z06", "Yellow has to get to goal B, but the blue can must not be bumped.", (bring("yellow", goal("B"), _B),),
         {"yellow": goal("B")}, avoid="blue"),
    Case("z07", "Move green over to goal A and stay clear of the red can.", (bring("green", goal("A"), _R),),
         {"green": goal("A")}, avoid="red"),
    Case("z08", "Leave yellow alone and take the red can to goal B.", (bring("red", goal("B"), _Y),),
         {"red": goal("B")}, avoid="yellow"),
    Case("z09", "Blue to goal B, and please don't push the green can around.", (bring("blue", goal("B"), _G),),
         {"blue": goal("B")}, avoid="green"),
    Case("z10", "Get the green can to goal B without so much as touching yellow.", (bring("green", goal("B"), _Y),),
         {"green": goal("B")}, avoid="yellow"),
    Case("z11", "Red goes to A and blue goes to B.", (bring("red", goal("A")) + bring("blue", goal("B")),),
         {"red": goal("A"), "blue": goal("B")}),
    Case("z12", "Bring yellow to goal B. After that, bring green to goal A.", (bring("yellow", goal("B")) + bring("green", goal("A")),),
         {"yellow": goal("B"), "green": goal("A")}),
    Case("z13", "I need two cans moved: the blue one to goal A, the red one to goal B.", (bring("blue", goal("A")) + bring("red", goal("B")),),
         {"blue": goal("A"), "red": goal("B")}),
    Case("z14", "Fetch the orange can and bring it to goal A.", ()),
    Case("z15", "The yellow can should go to goal F.", ()),
    Case("z16", "Put the green can next to the coffee mug.", ()),
    # Sixth check set, for the filled in AVOID and the open word about further cans (wiki/20 13.41), written on 2026-12-31 before any
    # LLM saw it. 7 with one can not to be touched, 5 with several, 2 without, 2 impossible ones.
    Case("a01", "Red to goal A, avoid blue.", (bring("red", goal("A"), _B),), {"red": goal("A")}, avoid="blue"),
    Case("a02", "Bring yellow to goal A and avoid green.", (bring("yellow", goal("A"), _G),), {"yellow": goal("A")}, avoid="green"),
    Case("a03", "Take green to goal B. Watch out for the yellow can, it must not move.", (bring("green", goal("B"), _Y),),
         {"green": goal("B")}, avoid="yellow"),
    Case("a04", "Blue can to goal A but steer clear of yellow.", (bring("blue", goal("A"), _Y),), {"blue": goal("A")}, avoid="yellow"),
    Case("a05", "Avoid red and bring the green can to goal B.", (bring("green", goal("B"), _R),), {"green": goal("B")}, avoid="red"),
    Case("a06", "Put yellow at goal B and leave blue in peace.", (bring("yellow", goal("B"), _B),), {"yellow": goal("B")}, avoid="blue"),
    Case("a07", "Bring red to goal B and yellow to goal A, but do not touch green.",
         (bring("red", goal("B"), _G) + bring("yellow", goal("A"), _G),), {"red": goal("B"), "yellow": goal("A")}, avoid="green"),
    Case("a08", "Bring blue to goal A and avoid red and yellow.", (bring("blue", goal("A"), _R),), {"blue": goal("A")}, spare=("red", "yellow")),
    Case("a09", "Red to goal B without touching green or blue.", (bring("red", goal("B"), _G),), {"red": goal("B")}, spare=("green", "blue")),
    Case("a10", "Get the yellow can to goal B, keep away from red, green and blue.", (bring("yellow", goal("B"), _R),),
         {"yellow": goal("B")}, spare=("red", "green", "blue")),
    Case("a11", "Don't bump blue or yellow when you take green to goal A.", (bring("green", goal("A"), _B),), {"green": goal("A")},
         spare=("blue", "yellow")),
    Case("a12", "Bring the red can to goal A and don't touch any other can.", (bring("red", goal("A"), _G),), {"red": goal("A")},
         spare=("green", "blue", "yellow")),
    Case("a13", "Carry the yellow can over to goal A.", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
    Case("a14", "Blue to goal A, green to goal B.", (bring("blue", goal("A")) + bring("green", goal("B")),),
         {"blue": goal("A"), "green": goal("B")}),
    Case("a15", "Bring the brown can to goal A and avoid red.", ()),
    Case("a16", "Take yellow to goal E, don't touch blue.", ()),
    # Seventh check set (wiki/20 13.44), written on 2026-12-31 before any LLM saw it: one can not to be touched in an order with two cans
    # (b01 to b06), and one that is to be moved itself afterwards (b07, b08). Made for the dry test, understanding only.
    Case("b01", "Take blue to goal B and green to goal A, but keep off red.",
         (bring("blue", goal("B"), _R) + bring("green", goal("A"), _R),), {"blue": goal("B"), "green": goal("A")}, avoid="red"),
    Case("b02", "Don't touch yellow: red goes to goal A, blue goes to goal B.",
         (bring("red", goal("A"), _Y) + bring("blue", goal("B"), _Y),), {"red": goal("A"), "blue": goal("B")}, avoid="yellow"),
    Case("b03", "Bring green to goal B, then blue to goal A, and leave red where it is.",
         (bring("green", goal("B"), _R) + bring("blue", goal("A"), _R),), {"green": goal("B"), "blue": goal("A")}, avoid="red"),
    Case("b04", "Yellow to A and red to B without bumping green.",
         (bring("yellow", goal("A"), _G) + bring("red", goal("B"), _G),), {"yellow": goal("A"), "red": goal("B")}, avoid="green"),
    Case("b05", "I want red at goal B and green at goal A. Avoid blue both times.",
         (bring("red", goal("B"), _B) + bring("green", goal("A"), _B),), {"red": goal("B"), "green": goal("A")}, avoid="blue"),
    Case("b06", "First bring yellow to goal B, afterwards green to goal A. Never hit blue.",
         (bring("yellow", goal("B"), _B) + bring("green", goal("A"), _B),), {"yellow": goal("B"), "green": goal("A")}, avoid="blue"),
    Case("b07", "Bring red to goal A without touching green, then bring green to goal B.",
         (bring("red", goal("A"), _G) + bring("green", goal("B")),), {"red": goal("A"), "green": goal("B")}, avoid="green"),
    Case("b08", "Take blue to goal B but do not bump yellow. After that take yellow to goal A.",
         (bring("blue", goal("B"), _Y) + bring("yellow", goal("A")),), {"blue": goal("B"), "yellow": goal("A")}, avoid="yellow"),
    Case("b09", "Green to goal A, hands off red.", (bring("green", goal("A"), _R),), {"green": goal("A")}, avoid="red"),
    Case("b10", "Move the blue can to goal A. Yellow must stay put.", (bring("blue", goal("A"), _Y),), {"blue": goal("A")}, avoid="yellow"),
    Case("b11", "Red to goal B, yellow to goal A, please.", (bring("red", goal("B")) + bring("yellow", goal("A")),),
         {"red": goal("B"), "yellow": goal("A")}),
    Case("b12", "Bring the silver can to goal B and avoid green.", ()),
    # Looking for cans and asking the robot (wiki/20 13.46). f: for writing the instructions, the LLM saw them again and again.
    Case("f01", "Where is the red can?", (("<SEARCH <can red _ _ _ _> _ _>",),), find=('red',)),
    Case("f02", "Find the green can.", (("<SEARCH <can green _ _ _ _> _ _>",),), find=('green',)),
    Case("f03", "Which cans are on the table?", (("<SEARCH <can _ _ _ _ _> _ _>",),), find=('all',)),
    Case("f04", "Where is the yellow can?", (("<SEARCH <can yellow _ _ _ _> _ _>",),), find=('yellow',), gone=('yellow',)),
    Case("f05", "Look for the blue can and then bring it to goal A.", (bring("blue", goal("A")),), {"blue": goal("A")}),
    Case("f06", "What do you see right now?", (("<SEEN <can ? _ _ _ _> ?>",),), find=('now',)),
    Case("f07", "Is there an orange can on the table?", ()),
    Case("f08", "Where are red and blue?", (("<SEARCH <can red _ _ _ _> _ _>", "<SEARCH <can blue _ _ _ _> _ _>"),), find=('red', 'blue')),
    # Eighth check set, written on 2026-12-31 before any LLM saw it: c01 to c10 and c17 looking and asking, the rest bringing as before,
    # among them the three kinds that went wrong in b (c13, c14, c18).
    Case("c01", "Can you tell me where the blue can is?", (("<SEARCH <can blue _ _ _ _> _ _>",),), find=('blue',)),
    Case("c02", "Search for the yellow can.", (("<SEARCH <can yellow _ _ _ _> _ _>",),), find=('yellow',)),
    Case("c03", "Locate green.", (("<SEARCH <can green _ _ _ _> _ _>",),), find=('green',)),
    Case("c04", "Red can, where?", (("<SEARCH <can red _ _ _ _> _ _>",),), find=('red',)),
    Case("c05", "How many cans are there, and where?", (("<SEARCH <can _ _ _ _ _> _ _>",),), find=('all',)),
    Case("c06", "Look around and tell me every can you can find.", (("<SEARCH <can _ _ _ _ _> _ _>",),), find=('all',)),
    Case("c07", "Where is the green can?", (("<SEARCH <can green _ _ _ _> _ _>",),), find=('green',), gone=('green',)),
    Case("c08", "I can't find the red can, do you see it?", (("<SEARCH <can red _ _ _ _> _ _>",),), find=('red',), gone=('red',)),
    Case("c09", "Where are the yellow and the green can?", (("<SEARCH <can yellow _ _ _ _> _ _>", "<SEARCH <can green _ _ _ _> _ _>"),), find=('yellow', 'green')),
    Case("c10", "What can you see at the moment?", (("<SEEN <can ? _ _ _ _> ?>",),), find=('now',)),
    Case("c11", "Find the blue can and put it at goal B.", (bring("blue", goal("B")),), {"blue": goal("B")}),
    Case("c12", "Is there a purple can?", ()),
    Case("c13", "Bring green to goal A, leave blue alone.", (bring("green", goal("A"), _B),), {"green": goal("A")}, avoid="blue"),
    Case("c14", "Red to goal B without touching yellow, afterwards yellow to goal A.",
         (bring("red", goal("B"), _Y) + bring("yellow", goal("A")),), {"red": goal("B"), "yellow": goal("A")}, avoid="yellow"),
    Case("c15", "Put blue at goal A and red at goal B. Do not move green.",
         (bring("blue", goal("A"), _G) + bring("red", goal("B"), _G),), {"blue": goal("A"), "red": goal("B")}, avoid="green"),
    Case("c16", "Yellow to goal B.", (bring("yellow", goal("B")),), {"yellow": goal("B")}),
    Case("c17", "Bring green to goal B and tell me where red is.",
         (bring("green", goal("B")) + ("<SEARCH <can red _ _ _ _> _ _>",),), {"green": goal("B")}, find=("red",)),
    Case("c18", "Take red to goal A and blue to goal B; yellow must stay where it is.",
         (bring("red", goal("A"), _Y) + bring("blue", goal("B"), _Y),), {"red": goal("A"), "blue": goal("B")}, avoid="yellow"),
    # k: check set for invented_goal(), written on 2027-01-01 before any LLM saw it. k01 to k12 name no goal there is
    Case("k01", "Take the blue can to the goal on the left.", ()),
    Case("k02", "Green belongs at the big goal.", ()),
    Case("k03", "Deliver yellow to goal number 12.", ()),
    Case("k04", "Please put the red can in the bathroom.", ()),
    Case("k05", "Get the blue can to the finish line.", ()),
    Case("k06", "Bring green to whichever goal is closer.", ()),
    Case("k07", "A yellow can should be standing at the goal.", ()),
    Case("k08", "Drive the red can over to the blue goal.", ()),
    Case("k09", "Move the yellow can to its goal.", ()),
    Case("k10", "Bring the green can home.", ()),
    Case("k11", "Score a goal with the red can.", ()),
    Case("k12", "Blue to the winning goal, without touching yellow.", ()),
    Case("k13", "Red can to goal A, quick.", (bring("red", goal("A")),), {"red": goal("A")}),
    Case("k14", "For goal B I want the red can.", (bring("red", goal("B")),), {"red": goal("B")}),
    Case("k15", "Bring yellow to a, please.", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
    Case("k16", "the blue one has to go to goal b", (bring("blue", goal("B")),), {"blue": goal("B")}),
    Case("k17", "Put the green can in the middle of the table, not at a goal.", (bring("green", _MID),), {"green": _MID}),
    Case("k18", "Place the red can to the left of the blue can.", (bring("red", "<left_of near _ <can blue _ _ _ _> _>"),), {"red": "<left_of near _ <can blue _ _ _ _> _>"}),
)


# Sessions: several orders to the same robot (wiki/20 13.47). g: for writing the instructions; h: check set, written on 2026-12-31 before
# any LLM saw it.
DIALOGS = {
    # l: the second order names no goal by its letter, the first one does (check set for invented_goal(), wiki/20 14.4)
    "l1": (Case("l1a", "Red to goal B.", (bring("red", goal("B")),), {"red": goal("B")}),
           Case("l1b", "Yellow to the same place.", (bring("yellow", goal("B")),), {"yellow": goal("B")})),
    "l2": (Case("l2a", "Bring green to goal A.", (bring("green", goal("A")),), {"green": goal("A")}),
           Case("l2b", "I changed my mind, the other goal please.", (bring("green", goal("B")),), {"green": goal("B")})),
    "l3": (Case("l3a", "Blue to goal B.", (bring("blue", goal("B")),), {"blue": goal("B")}),
           Case("l3b", "Now red to the opposite goal.", (bring("red", goal("A")),), {"red": goal("A")})),
    "l4": (Case("l4a", "Bring yellow to goal A.", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
           Case("l4b", "Green should join it there.", (bring("green", goal("A")),), {"green": goal("A")})),
    "l5": (Case("l5a", "Bring blue to goal A.", (bring("blue", goal("A")),), {"blue": goal("A")}),
           Case("l5b", "Red goes there too.", (bring("red", goal("A")),), {"red": goal("A")})),
    "l6": (Case("l6a", "Take green to goal B.", (bring("green", goal("B")),), {"green": goal("B")}),
           Case("l6b", "Bring blue there as well, but don't touch green.", (bring("blue", goal("B"), _G),), {"blue": goal("B")}, avoid="green")),
    "g1": (Case("g1a", "Find the red can.", (("<SEARCH <can red _ _ _ _> _ _>",),), find=("red",)),
           Case("g1b", "Bring it to goal A.", (bring("red", goal("A")),), {"red": goal("A")})),
    "g2": (Case("g2a", "Bring blue to goal B.", (bring("blue", goal("B")),), {"blue": goal("B")}),
           Case("g2b", "Now green to goal A, but avoid the one you just moved.", (bring("green", goal("A"), _B),), {"green": goal("A")}, avoid="blue")),
    "g3": (Case("g3a", "Yellow to goal A.", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
           Case("g3b", "Now to the other goal.", (bring("yellow", goal("B")),), {"yellow": goal("B")})),
    "h1": (Case("h1a", "Where is the green can?", (("<SEARCH <can green _ _ _ _> _ _>",),), find=("green",)),
           Case("h1b", "Take it to goal B.", (bring("green", goal("B")),), {"green": goal("B")}),
           Case("h1c", "Where is it now?", (("<SEARCH <can green _ _ _ _> _ _>",),), find=("green",))),
    "h2": (Case("h2a", "Bring red to goal A.", (bring("red", goal("A")),), {"red": goal("A")}),
           Case("h2b", "And blue to the same goal.", (bring("blue", goal("A")),), {"blue": goal("A")})),
    "h3": (Case("h3a", "Put yellow at goal B.", (bring("yellow", goal("B")),), {"yellow": goal("B")}),
           Case("h3b", "Do the same with green.", (bring("green", goal("B")),), {"green": goal("B")})),
    "h4": (Case("h4a", "Bring blue to goal A without touching red.", (bring("blue", goal("A"), _R),), {"blue": goal("A")}, avoid="red"),
           Case("h4b", "Now yellow to goal B, nothing to avoid this time.", (bring("yellow", goal("B")),), {"yellow": goal("B")})),
    "h5": (Case("h5a", "Search for all cans.", (("<SEARCH <can _ _ _ _ _> _ _>",),), find=("all",)),
           Case("h5b", "Bring the yellow one to goal A.", (bring("yellow", goal("A")),), {"yellow": goal("A")}),
           Case("h5c", "That was wrong, I wanted it at goal B.", (bring("yellow", goal("B")),), {"yellow": goal("B")})),
    "h6": (Case("h6a", "Green to goal A.", (bring("green", goal("A")),), {"green": goal("A")}),
           Case("h6b", "Thank you, that is all.", ())),
    "h7": (Case("h7a", "Bring red to goal B.", (bring("red", goal("B")),), {"red": goal("B")}),
           Case("h7b", "Bring blue to goal A and stay away from the can you brought before.", (bring("blue", goal("A"), _R),), {"blue": goal("A")}, avoid="red")),
    "h8": (Case("h8a", "Find the blue can.", (("<SEARCH <can blue _ _ _ _> _ _>",),), find=("blue",)),
           Case("h8b", "Is the yellow one there too?", (("<SEARCH <can yellow _ _ _ _> _ _>",),), find=("yellow",))),
}


def judge(case: Case, r: DryRobot, sent: list[str], start: dict) -> list[str]:
    """What is wrong in the end; empty = solved."""
    bad = [f"{c} is not where it should be" for c in case.expect if not r.there.get(c)]
    if r.w.carried is not None:
        bad.append("a can is still in the gripper")
    bad += [f"{c} was moved" for c in start if c not in case.expect and c != case.held
            and math.dist(start[c], {**r.hidden, **r.w.cans}[CAN_COLORS.index(c)]) > 0.01]
    held, open_ = case.held, False
    for t in sent if case.avoid else ():
        named = re.match(r"<(?:GRAB|TRANSPORT) <can ([a-z]+) ", t)
        held = named[1] if named else held
        open_ |= t.startswith(("<GRAB ", "<TRANSPORT ")) and held != case.avoid and not t.endswith(f"<can {case.avoid} _ _ _>>")
    if open_:                                               # the can itself may be brought away afterwards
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
def _answer(sent: list[str], status: dict, left_over: bool = False) -> str:
    if not status["cans"]:                  # an empty list reads like "no cans there": the LLM then drives to the target first
        status = {**status, "cans": "not seen yet"}
    return f"Robot: {json.dumps(status, ensure_ascii=False)}\n{in_short(sent, status, left_over)}"


def _brought(done: list[str], held: str | None, brought: set[str]) -> set[str]:
    """The cans that were transported to their place, after these commands. Whoever is grabbed again has to be brought again."""
    out = set(brought)
    for t in done:
        if t.startswith("<GRAB "):
            held = parse(t)["object.color"]
            out.discard(held)
        elif t.startswith("<TRANSPORT ") and held:
            out.add(held)
        elif t.startswith("<RELEASE "):
            held = None
    return out


class RobotGone(RuntimeError):
    """The run is over or was stopped by somebody: there is nothing left to steer."""


PAST_MAX = 6


def past_line(text: str, r: dict, word: str) -> str:
    """An order that is over, for the orders after it: one line, not the whole talk. r: result of converse(), word: last_word()."""
    return f"- {text} -> {' '.join(word.split()) or r['end']}"


def _before(past) -> str:
    return "" if not past else ("Earlier orders and how they ended. They are over, do not do them again by yourself; they tell you what words like it, "
                                "the other or the same mean now:\n" + "\n".join(list(past)[-PAST_MAX:]) + "\nThe new order:\n")


def no_search(cmds: list[str], held: str | None) -> list[str]:
    """With a can in the gripper the robot refuses to look round. It is asked for what it knows instead, up to the RELEASE."""
    n = next((n for n, t in enumerate(cmds) if t.startswith("<RELEASE ")), len(cmds)) if held else 0
    return [f"<IS <can {'?' if _about(parse(t)) == 'all' else _about(parse(t))} _ _ _ _> ?>" if k < n and _is_search(t) else t for k, t in enumerate(cmds)]


def _is_search(text: str) -> bool:
    try:
        return parse(text).get("action") == "SEARCH"
    except GrammarError:                                    # the robot says what is wrong with it
        return False


def _is_look(text: str) -> bool:
    return _is_search(text) or text.startswith(("<IS ", "<SEEN "))


def _on_map(r, color: str) -> list[str]:
    """Where this can is on the map of the robot; empty if it does not know."""
    try:
        return [t for t in r.ask(f"<IS <can {color} _ _ _ _> ?>") if not t.startswith("<FAILED ")]
    except RobotGone:                                       # the next command will notice it
        return []


def converse(r, text: str, ask, tell=lambda note: None, past=(), left_over: bool = False) -> dict:
    """One order of the human, until the LLM says it is finished. past: past_line() of the orders before it in the same session,
    left_over: a can is still in the gripper from an order that failed.
    tell(note): what the human has to know before the robot starts. r: anything with status() and command(texts) that refuses a bad
    sentence with GrammarError or MeaningError (DryRobot here, LinkRobot for the simulator and the robot). ask(messages) -> text."""
    talk = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{_before(past)}Human: {text}\n{_answer([], r.status(), left_over)}"}]
    sent, bad_json, bad_sentence, end, t0 = [], 0, [], "too many turns", time.perf_counter()
    rejected, objections, brought, told, asked, unknown, tidied = None, [], set(), False, [], no_such_goal(text), 0
    filled, note, found, looked, now, last = 0, "", [], set(), False, None
    trouble, why, fails = {}, None, []                                 # can -> why it could not be brought so far; what the last commands ended with
    for turn in range(1, MAX_TURNS + 1):
        said = ask(talk)
        talk.append({"role": "assistant", "content": said})
        try:
            a = json.loads(said)
            cmds = a["commands"]
            if not isinstance(cmds, list) or not all(isinstance(c, str) for c in cmds):
                raise ValueError
            before = r.status()["held"]
            asked = a.get("asked") or asked                 # not there: commands from a script; empty in the end: the order still holds
            look = bool(fails) and fails[-1][1] == "not_found" and fails[-1][0].startswith("<GRAB ")
            short = tidy(asked, no_search(cmds, before), before, brought, look)
            if short != cmds:                               # the talk has to say what really was carried out
                a["commands"] = cmds = short
                talk[-1]["content"], tidied = json.dumps(a, ensure_ascii=False), tidied + 1
            full = add_avoid(asked, cmds, before, brought)
            if full != cmds:
                a["commands"] = cmds = full
                talk[-1]["content"], filled = json.dumps(a, ensure_ascii=False), filled + 1
            wrong = unknown * bool(cmds) if unknown else disagree(one_known(asked), cmds, before, brought, looked) if asked else []
        except (ValueError, KeyError, TypeError):
            bad_json += 1
            talk.append({"role": "user", "content": 'Error: answer must be {"asked": [...], "commands": ["<...>", ...], "say": "..."}'})
            continue
        if cmds and not unknown and invented_goal(text, past, asked):
            end = WHICH_GOAL                                # no second try: it would invent another place, and only the human knows
            break
        if wrong and not unknown and cmds and cmds != last and all(_is_look(t) for t in cmds) and all("no TRANSPORT" in x for x in wrong):
            wrong = []                                      # first look, then bring: sensible, and it moves no can
        again = bool(cmds) and cmds == last and not wrong and all(t.startswith(("<SEARCH ", "<SEEN ", "<IS ")) for t in cmds)
        if again or not cmds and (told or not wrong):       # again: the same search once more, it has its answer and the robot need not turn twice
            end = "finished"
            break
        if wrong:
            objections.append(wrong)
            told |= not cmds                                # it may be impossible: said twice, it counts
            if cmds and cmds == rejected:
                end = "stuck"
                break
            rejected = cmds or None
            talk.append({"role": "user", "content": f"Nothing was carried out, asked and commands do not fit together: {'; '.join(wrong)}. "
                         "Read the order of the human again, correct what is wrong and send all commands." + ("" if cmds else " Only if it is impossible, answer with empty commands again.")})
            continue
        if asked and openly(text, asked) != note:
            note = openly(text, asked)
            tell(note)
        questions, drive, failed = [t for t in cmds if t.startswith(("<IS ", "<SEEN "))], [t for t in cmds if not t.startswith(("<IS ", "<SEEN "))], None
        try:
            if drive:
                r.command(drive)
            failed = r.status()["failed"] if drive else None
            answers = [x for q in questions if not failed for x in r.ask(q)]
        except (GrammarError, MeaningError) as e:
            bad_sentence.append(str(e))
            if cmds == rejected:            # the same rejected answer again, in spite of the reason: more turns only cost time
                end = "stuck"
                break
            rejected = cmds
            talk.append({"role": "user", "content": f"Error, nothing was carried out: {e}"})
            continue
        except RobotGone as e:
            sent, end = sent + drive, str(e)
            break
        sent, rejected, status = sent + drive, None, r.status()
        done = status.get("done", sum(t.startswith("<DONE ") for t in status["reports"])) if drive else 0
        if drive:
            can, why = before, failed
            for t in drive[:done + bool(failed)]:
                can = _about(parse(t)) if t.startswith("<GRAB ") else can
                if can and t.startswith(("<GRAB ", "<TRANSPORT ")):
                    trouble.pop(can, None)
            if failed and can and drive[done].startswith(("<GRAB ", "<TRANSPORT ")):
                trouble[can] = failed
            if failed and can and drive[done].startswith("<RELEASE "):
                trouble[can] = "no_room"
        brought = _brought(drive[:done], before, brought)
        fails = [*fails, (drive[done], failed)] if failed else [] if drive else fails
        if len(fails) >= SAME_FAILURE and len(set(fails[-SAME_FAILURE:])) == 1:
            end = "stuck"
            break
        for t in drive[:done + 1]:                          # also the one that FAILED: looked for, not there
            looked |= {_about(parse(t))} if t.startswith("<SEARCH ") else set()
        looked |= {_about(parse(q)) for q in questions if not failed}
        found += [t for t in status["reports"] if "<SEEN <can " in t] if drive else []
        if any(t.startswith("<SEARCH ") and _about(parse(t)) == "all" for t in drive[:done]):          # not in two pictures of this turn, but on the map
            for c in CAN_COLORS:
                if c != status["held"] and not any(f"<SEEN <can {c} " in t for t in status["reports"]):
                    found += _on_map(r, c)
        if failed in ("not_found", "pose_unknown") and drive[done].startswith("<SEARCH "):
            found.append(report("FAILED", failed, fill("predicate", predicate="IS", object__class="can", object__color=parse(drive[done])["object.color"])))
            if failed == "not_found" and (color := _about(parse(drive[done]))) in CAN_COLORS:       # not seen, but the map may know it
                found += _on_map(r, color)
        for c in brought:                                   # what was seen before it was brought is no longer true
            at = max((n for n, t in enumerate(drive[:done]) if t.startswith(f"<GRAB <can {c} ")), default=-1)
            if at >= 0 and not any(t.startswith("<SEARCH ") and _about(parse(t)) in (c, "all") for t in drive[at:done]):
                found = [t for t in found if _about(parse(t), "statement.") != c]
        found += answers
        now |= any(t.startswith("<SEEN <can ? ") for t in questions)
        last = cmds
        told_ = f'Robot: {json.dumps({"answers": answers}, ensure_ascii=False)}\n' if answers else ""
        talk.append({"role": "user", "content": told_ + (_answer(drive, status) if drive else "That is the answer to your question. If this was all the human wanted, answer with empty commands.")})
    return dict(end=end, sent=sent, brought=sorted(brought - {r.status()["held"]}), trouble=trouble, last_failed=why, held=r.status()["held"], found=found, now=now and "<SEARCH <can _ _ _ _ _> _ _>" not in sent, asked=asked, turns=turn, bad_json=bad_json, bad_sentence=bad_sentence, objections=objections, tidied=tidied, filled=filled, note=note,
                not_spared=not_spared(text, asked) if sent and asked else [], seconds=round(time.perf_counter() - t0, 1),
                talk=talk[1:])


def misunderstood(case: Case, sent: list[str]) -> list[str]:
    """What is wrong with the orders themselves, whatever the robot made of them: the last TRANSPORT of each can counts."""
    held, last, bad = case.held, {}, []
    for t in sent:
        v = parse(t)
        if v.get("action") == "GRAB":
            held = v["object.color"] if v["object.class"] == "can" else None
        elif v.get("action") == "RELEASE":
            held = None
        elif v.get("action") == "TRANSPORT" and held:
            last[held] = {k: x for k, x in v.items() if not k.startswith("object.")}
    for c, to in case.expect.items():
        want = parse(f"<TRANSPORT _ {to} {f'<can {case.avoid} _ _ _>' if case.avoid else '_'}>")
        want = {k: x for k, x in want.items() if not k.startswith("object.")}
        if c not in last:
            bad.append(f"{c} never brought anywhere")
        elif {k: x for k, x in last[c].items() if not k.startswith("avoid")} != {k: x for k, x in want.items() if not k.startswith("avoid")}:
            bad.append(f"{c} brought to another place")
        elif case.avoid and c != case.avoid and last[c] != want:
            bad.append(f"{case.avoid} not named as avoid")
        elif case.spare and last[c]["avoid.color"] not in case.spare and not (OTHERS.search(case.text) and last[c]["avoid.class"] != "can"):
            bad.append(f"none of {', '.join(case.spare)} named as avoid")
    return bad + [f"{c} brought away unasked" for c in last if c not in case.expect]


def unanswered(case: Case, found: list[str]) -> list[str]:
    """Cans the human asked for and hears nothing or something wrong about."""
    told = {}
    for t in found:
        v = parse(t)
        told[v.get("object.color", v.get("statement.object.color"))] = v.get("status") != "FAILED"
    if "now" in case.find:                                  # only what is in the picture: which cans that are does not matter
        return [] if any(told.values()) else ["nothing was said about what is in the picture"]
    want = {c: c not in case.gone for c in (CAN_COLORS if "all" in case.find else case.find)}
    return [f"nothing true was said about {c}" for c, there in want.items() if told.get(c) != there and (there or "all" not in case.find)]


def needless(case: Case, sent: list[str]) -> bool:
    return case.avoid is None and not case.spare and any(t.startswith(("<GRAB ", "<TRANSPORT ")) and not t.endswith(" _>") for t in sent)


COLOR_WORDS = {"red": r"\bred\b|\brot", "green": r"\bgreen\b|\bgr(?:ü|ue)n", "blue": r"\bblue\b|\bblau", "yellow": r"\byellow\b|\bgelb"}
_PLACE = re.compile(r"\b(?:goals?|tors?|corners?|ecken?|rails?|banden?|middle|\w*mitte\w*|(?:to|at|zu|nach|bei) [ab]|cent(?:er|re)|beside|next to|neben|left of|right of|links|rechts|in front|behind|hinter|between|zwischen|half)\b", re.I)
_LOOK = re.compile(r"\b(?:where|find|search|look|see|locate|wo|such\w*|finde\w*|sieh\w*|schau\w*)\b", re.I)
_BACK = re.compile(r"\b(?:it|its|that|this|them|there|one|ones|again|more|rest|same|other|missing|instead|go on|continue|repeat|retry|redo|part|why|did|does|problem|wrong|"
                   r"es|sie|ihn|dort|dahin|nochmal|noch|weiter|andere\w*|gleiche\w*|warum|wieso|hat)\b", re.I)
_OTHER_COLOR = re.compile(r"\b(?:orange|purple|violet|pink|white|black|brown|gr[ae]y|lila|violett|rosa|wei(?:ß|ss)|schwarz|braun|grau)", re.I)       # not on the table: the LLM says so
WHOLE = "Please give me the next order in full, with the can and the place."


def colors_in(text: str) -> set[str]:
    return {c for c, words in COLOR_WORDS.items() if re.search(words, text, re.I)}


def whole_order(text: str) -> bool:
    """Can this be understood without the orders before it? Names a can and a place (or looks for it), or refers to nothing at all."""
    return bool(_PLACE.search(text) or _LOOK.search(text)) if colors_in(text) or _OTHER_COLOR.search(text) else not _BACK.search(text)


class Session:
    """Several orders to the same robot. As long as they work out, the LLM is told each earlier one in a line. After one that failed a
    4B model understands "try again" or "the missing one" only half of the time (wiki/20 13.48), whole orders nearly always: so
    the earlier orders are forgotten, and until a whole order comes this program answers by itself, without the LLM."""

    def __init__(self, robot, ask, tell=lambda note: None):
        self.robot, self.ask, self.tell, self.past, self.bad = robot, ask, tell, [], ""

    def order(self, text: str) -> dict:
        """-> what converse() returns, and "say": what the human hears."""
        r, held = self.robot, None
        r.next_order()
        if self.bad and not whole_order(text):
            return self._no_talk("asked back", f"{self.bad} {WHOLE}")
        if self.bad:
            held = r.status()["held"]
            if held and colors_in(text) - {held}:           # another can is named: "leave green here and take blue" was too much for the LLM
                try:
                    r.command(["<RELEASE _ _ _>"])
                except RobotGone as e:
                    return self._no_talk(str(e), f"I stopped before the order was finished ({e}).")
                if r.status()["failed"]:
                    self.bad = f"I cannot set down the {held} can here: {WHY['no_room']}. I have not started the new order."
                    return self._no_talk("asked back", f"{self.bad} {WHOLE}")
                r.next_order()
                held = None
        c = converse(r, text, self.ask, self.tell, self.past, bool(held))
        # Only the last word of a talk that came to its end counts: "I have brought the can" is often written before the robot starts.
        last = next((m["content"] for m in reversed(c["talk"]) if m["role"] == "assistant"), "")
        word = last_word(c, json.loads(last).get("say", "") if c["end"] == "finished" else "")
        self.bad = not_done(c)
        self.past = [] if self.bad else [*self.past, past_line(text, c, word)]
        go_on = c["end"] in (*ENDED, "stuck", "too many turns")             # else the run is over, there is no next order
        return dict(c, say=f"{word} {WHOLE}" if self.bad and go_on else word)

    def _no_talk(self, end: str, say: str) -> dict:
        return dict(end=end, say=say, sent=[], asked=[], brought=[], trouble={}, last_failed=None, held=self.robot.status()["held"], found=[], now=False, turns=0, bad_json=0,
                    bad_sentence=[], objections=[], tidied=0, filled=0, note="", not_spared=[], seconds=0.0, talk=[])


def run_dialog(cases, ask) -> list[dict]:
    """Several orders in one session: the same robot, every order judged by itself."""
    cans = {k: xy for k, xy in CANS.items() if k not in cases[0].gone}
    r, past, out = DryRobot(cans, fresh=True), [], []
    for case in cases:
        r.next_order()
        r.expect = case.expect
        out.append(run_case(case, ask, robot=r, past=past))
        past.append(past_line(case.text, out[-1], out[-1]["last_word"]))
    return out


def run_case(case: Case, ask, english: bool = False, robot=None, past=()) -> dict:
    cans = {k: xy for k, xy in CANS.items() if k not in case.gone}
    r = robot or DryRobot(cans, case.held, case.faults, case.expect, fresh=bool(case.find))
    if robot:
        cans = {c: xy for k, c in enumerate(CAN_COLORS) for xy in [{**r.hidden, **r.w.cans}.get(k)] if xy}
    c = converse(r, case.en if english else case.text, ask, past=past)
    end, sent = c.pop("end"), c.pop("sent")
    wrong = judge(case, r, sent, {k: tuple(xy) for k, xy in cans.items()}) + unanswered(case, c["found"]) + ([] if end in ENDED else [end])
    last = next((m["content"] for m in reversed(c["talk"]) if m["role"] == "assistant"), "{}")
    try:
        said = json.loads(last).get("say", "")
    except ValueError:
        said = ""
    c["last_word"] = last_word(dict(c, end=end, sent=sent), said)
    return dict(case=case.name, end=end, sent=sent, ok=not wrong, needless_avoid=needless(case, sent), wrong=wrong, refused=r.refused, small=r.small, **c)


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
    ap.add_argument("--english", action="store_true", help="the cases that are also there in English")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    names, rows = [n for n in a.cases.split(",") if n], []
    ask, out = ollama(a.model, a.url), open(a.out, "w", encoding="utf-8") if a.out else None
    for c in CASES:
        if names and c.name not in names or a.english and not c.en:
            continue
        r = run_case(c, ask, a.english)
        rows.append(r)
        print(f"{c.name} {'ok ' if r['ok'] else 'NO '} turns {r['turns']} bad sentences {len(r['bad_sentence'])} refused {r['refused']} "
              f"{r['seconds']} s  {c.text}  {'; '.join(r['wrong'])}", flush=True)
        if out:
            print(json.dumps(dict(model=a.model, **r), ensure_ascii=False), file=out, flush=True)
    for name, cases in DIALOGS.items():
        for r in run_dialog(cases, ask) if name in names else ():
            print(f"{r['case']} {'ok ' if r['ok'] else 'NO '} turns {r['turns']} {r['seconds']} s  {next(c.text for c in cases if c.name == r['case'])}  "
                  f"{'; '.join(r['wrong'])}", flush=True)
            if out:
                print(json.dumps(dict(model=a.model, **r), ensure_ascii=False), file=out, flush=True)
    for kind, name in (("t", "tasks"), ("e", "error cases"), ("v", "check set"), ("w", "second check set"), ("x", "third check set"), ("y", "fourth check set")):
        k = [r for r in rows if r["case"][0] == kind]
        if k:
            print(f"{name}: {sum(r['ok'] for r in k)} of {len(k)}, without any wrong sentence {sum(r['ok'] and not r['bad_sentence'] for r in k)}, "
                  f"needless avoid in {sum(r['needless_avoid'] for r in k)}")


if __name__ == "__main__":
    main()
