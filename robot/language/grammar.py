"""Fixed-slot grammar: every sentence unrolls to the same number of slots.

  <Thing>     = < class color mark part selection >                    5 slots
  <Place>     = < relation distance perspective <Thing> >              8
  <Object>    = < class color mark part selection <Place> >           13
  <Target>    = < relation distance perspective <Object> <Thing> >    21
  <Command>   = < action <Object> <Target> <Thing> >                  40   (last thing = avoid)
  <Statement> = < predicate <Object> <Target> >                       35
  <Report>    = < status reason <Statement> >                         37

Every slot is written and holds one value. _ = any / not given; one _ for a whole block fills all its slots.
? = robot shall fill in (statements only).
"""

from __future__ import annotations

import re

THING = ["class", "color", "mark", "part", "selection"]
HEAD = ["relation", "distance", "perspective"]
PLACE = HEAD + [("anchor", THING)]
OBJECT = THING + [("place", PLACE)]
TARGET = HEAD + [("anchor", OBJECT), ("anchor2", THING)]
COMMAND = ["action", ("object", OBJECT), ("target", TARGET), ("avoid", THING)]
STATEMENT = ["predicate", ("object", OBJECT), ("target", TARGET)]
REPORT = ["status", "reason", ("statement", STATEMENT)]
BLOCKS = {"action": COMMAND, "predicate": STATEMENT, "status": REPORT}

CORE = {
    "action": ["GO", "FACE", "LOOK", "GRAB", "TRANSPORT", "RELEASE", "STOP", "ORIENT", "SEARCH"],
    "predicate": ["IS", "LOOKS", "FACES", "SEEN"],          # place on the own map, camera, body, in the picture now
    "status": ["DONE", "RUNNING", "FAILED"],
    "reason": ["not_found", "ambiguous", "unreachable", "precondition", "lost", "not_allowed",
               "pose_unknown"],                         # the robot no longer knows where it is (lost: the can is gone)
    "class": ["robot", "gripper", "nothing"],               # nothing: statements only
    "color": ["red", "green", "yellow", "blue"],
    "mark": [],
    "part": ["middle", "left_end", "right_end", "top", "bottom"],
    "selection": ["nearest", "farthest"],                   # not given: exactly one match, otherwise ask
    "relation": ["at", "in", "on", "under", "left_of", "right_of", "beside", "in_front_of", "behind", "between"],
    "distance": ["contact", "near"],                        # or a measure such as 30cm
    "perspective": ["robot", "frontal", "map"],
}
PROFILES = {
    "table": {"class": ["can", "goal", "rail", "corner", "half", "field"], "mark": ["A", "B", "short", "long"]},
    "room": {"class": ["door", "table", "chair", "wall", "corner", "room"], "mark": ["open", "closed", "big", "small"]},
    "workbench": {"class": ["screw", "hammer", "box", "table"], "mark": ["M5", "M6"], "part": ["handle", "head"]},
}
# Same word, same vector: the sender says "you", the robot says "me"
SYNONYMS = {"class": {"you": "robot", "me": "robot", "pusher": "gripper"}}
# action -> (object, target); "body" = only robot or gripper
RULES = {
    "GO": ("body", "yes"), "FACE": ("no", "yes"), "LOOK": ("no", "yes"), "GRAB": ("yes", "no"),
    "TRANSPORT": ("opt", "yes"), "RELEASE": ("opt", "no"), "STOP": ("no", "no"),
    "ORIENT": ("no", "no"),                                 # find out where you are and tell me
    "SEARCH": ("yes", "no"),                                # look around until the can is seen and say where it is
}
MEASURE = re.compile(r"(\d+(?:\.\d+)?)(mm|cm|m)")
METERS = {"mm": 0.001, "cm": 0.01, "m": 1.0}


class GrammarError(ValueError):
    """The sentence is malformed; the message names the slot and goes straight back to the sender."""


def slots(block, path: str = "") -> list[str]:
    """All slots of a block in fixed order, e.g. 'target.anchor.color'."""
    out: list[str] = []
    for e in block:
        out += [path + e] if isinstance(e, str) else slots(e[1], f"{path}{e[0]}.")
    return out


def words(profile: str = "table") -> dict[str, list[str]]:
    """Vocabulary per slot type: core plus profile."""
    return {t: ws + PROFILES[profile].get(t, []) for t, ws in CORE.items()}


def measure_m(word: str) -> float | None:
    m = MEASURE.fullmatch(word)
    return float(m[1]) * METERS[m[2]] if m else None


def kind_of(values: dict[str, str]) -> str:
    """'action' (command), 'predicate' (statement) or 'status' (report)."""
    return next(k for k in BLOCKS if k in values)


def parse(text: str, profile: str = "table", vocabulary: dict | None = None) -> dict[str, str]:
    """Text -> {slot: word}, always the complete slot list of its sentence kind."""
    tok, voc, pos = re.findall(r"[<>]|[^\s<>]+", text), vocabulary or words(profile), 0

    def take() -> str:
        nonlocal pos
        pos += 1
        return tok[pos - 1] if pos <= len(tok) else "end of text"

    def read(block, path: str) -> dict[str, str]:
        if (t := take()) != "<":
            raise GrammarError(f"{path[:-1] or 'sentence'}: expected '<', found '{t}'")
        out: dict[str, str] = {}
        for e in block:
            if isinstance(e, tuple):
                name, sub = e
                if pos < len(tok) and tok[pos] in ("_", "?"):
                    out |= dict.fromkeys(slots(sub, f"{path}{name}."), take())
                else:
                    out |= read(sub, f"{path}{name}.")
                continue
            t = take()
            t = SYNONYMS.get(e, {}).get(t, t)
            if t not in ("_", "?") and t not in voc[e] and not (e == "distance" and MEASURE.fullmatch(t)):
                raise GrammarError(f"slot {path}{e}: '{t}' does not fit here")
            out[path + e] = t
        if (t := take()) != ">":
            raise GrammarError(f"{path[:-1] or 'sentence'}: expected '>', found '{t}'")
        return out

    head = tok[1] if len(tok) > 1 else ""
    for kind, block in BLOCKS.items():
        if head in voc[kind]:
            out = read(block, "")
            if pos != len(tok):
                raise GrammarError(f"unexpected at the end: {tok[pos]}")
            validate(out)
            return out
    raise GrammarError(f"unknown head word: '{head}'")


def validate(v: dict[str, str]) -> None:
    """Rules that span several slots."""
    for p, rel in v.items():
        if not p.endswith("relation") or rel == "?":
            continue
        base = p[: -len("relation")]
        if (rel == "_") != (v[base + "anchor.class"] == "_"):
            raise GrammarError(f"{base[:-1]}: relation and anchor only together")
        if (rel == "between") != (v.get(base + "anchor2.class", "_") != "_"):
            raise GrammarError(f"{base[:-1]}: 'between' needs two anchors and is allowed in the target only")
        if rel == "_" and any(v[base + h] != "_" for h in ("distance", "perspective")):
            raise GrammarError(f"{base[:-1]}: distance and perspective need a relation")
    if "action" not in v:
        return
    if "?" in v.values():
        raise GrammarError("? is allowed in statements only")
    if "nothing" in v.values():
        raise GrammarError("nothing is allowed in statements only")
    for block, rule in zip(("object", "target"), RULES[v["action"]]):
        used = given(v, block)
        if rule == "body" and used and v[f"{block}.class"] not in ("robot", "gripper"):
            raise GrammarError(f"{v['action']}: {block} may only be you or gripper")
        if rule == "yes" and not used or rule == "no" and used:
            raise GrammarError(f"{v['action']}: {block} {'missing' if rule == 'yes' else 'not allowed'}")


def given(v: dict[str, str], block: str) -> bool:
    """True if any slot of the block is filled."""
    return any(w != "_" for p, w in v.items() if p.startswith(block + "."))


def fill(kind: str, **values: str) -> dict[str, str]:
    """Slot dict with everything _ except the given ones; '__' in a name stands for '.'."""
    out = dict.fromkeys(slots(BLOCKS[kind]), "_")
    for k, w in values.items():
        k = k.replace("__", ".")
        if k not in out:
            raise KeyError(k)
        out[k] = w
    return out


def render(v: dict[str, str]) -> str:
    """{slot: word} -> text; the robot is 'you' in commands and 'me' in statements and reports."""
    kind = kind_of(v)
    robot = "you" if kind == "action" else "me"

    def block(b, path: str) -> str:
        parts = []
        for e in b:
            if isinstance(e, str):
                w = v[path + e]
                parts.append(robot if e == "class" and w == "robot" else w)
                continue
            vals = {v[s] for s in slots(e[1], f"{path}{e[0]}.")}
            parts.append(vals.pop() if vals in ({"_"}, {"?"}) else block(e[1], f"{path}{e[0]}."))
        return "<" + " ".join(parts) + ">"

    return block(BLOCKS[kind], "")
