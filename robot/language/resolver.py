"""Resolver and checker: command + WorldState -> Order, then "is the order fulfilled?".

Everything is resolved once, on arrival. Later the chosen things are tracked, the words are not evaluated again; "left of
the red can" therefore keeps its meaning while the robot walks around it.

Asking back (user 2026-12-22): if a description fits several things the robot does not act. It sends one
<FAILED ambiguous <statement>> per candidate; the sender repeats the command more precisely. No dialogue state is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geometry import (CAN_R, FACE_TOL_DEG, GRIPPER_AHEAD, GRIPPER_R, PLACES, POINT_TOL, ROBOT_R, ROBOT_REACH, TABLE_X,
                       TABLE_Y, XY, MeaningError, Thing, body_thing, can_thing, margin, part_point, side, targets, view)
from .grammar import given, measure_m, parse
from .world import CAN_COLORS, WorldState

ORDER_VERSION = "order_v1"
ORIGINS = ("human", "llm", "planner")
RELEASE_BACK_M = 0.10           # RELEASE walks backwards about this far
RELEASE_MORE_M = 0.17           # and up to this far if the map shows room: after 0.10 every fifth can is still in the gripper (13.50)
TIE_M = 0.03                    # places closer together than this count as equally near


class Refusal(Exception):
    """The command is understood but cannot be carried out; reason is a word of the language."""

    def __init__(self, reason: str, detail: str, candidates: tuple[Thing, ...] = ()):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.candidates = reason, detail, tuple(candidates)


@dataclass(frozen=True)
class Goal:
    """The relation that has to become true, with the viewing direction frozen on arrival."""
    relation: str                   # a relation word, or "point" (a path relative to the robot)
    distance: str | float = "_"
    anchor: Thing | None = None
    f: XY = (1.0, 0.0)
    anchor2: Thing | None = None
    whole: bool = True              # False: a part was named, the point itself counts


@dataclass(frozen=True)
class Order:
    """order_v1: words above, geometry below. Skills read only this."""
    action: str
    origin: str
    subject: str = "robot"              # what has to arrive: "can", "robot" or "gripper"
    can: int | None = None              # can to grab / carried can
    target_xy: XY | None = None         # table frame, for the subject (FACE, LOOK: the point to look at)
    target_yaw: float | None = None
    tol_m: float = 0.0                  # how far the subject may be off target_xy with the goal still true
    avoid: tuple[int, ...] = ()
    avoid_unseen: bool = False          # the can to be avoided is not on the map: no reason to refuse, it may turn up on the way
    hint_xy: XY | None = None           # GRAB only: where the can goes next
    small: bool = False                 # small-step command (wiki/20 §5): a run with one counts as assisted
    goal: Goal | None = None
    room_m: float = 0.0                 # RELEASE only: so far behind the robot there is room, 0 if not more than RELEASE_BACK_M
    command: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Verdict:
    done: bool
    certain: bool                       # False: closer to the border than the map is accurate
    margin: float


def is_small(v: dict[str, str]) -> bool:
    """FACE, LOOK and every path relative to the robot itself."""
    return v["action"] in ("FACE", "LOOK") or v["target.anchor.class"] in ("robot", "gripper")


# -- which thing is meant? ---------------------------------------------------------------------------------------------
def _dist(word: str) -> str | float:
    m = measure_m(word)
    return word if m is None else m


def _current(t: Thing, w: WorldState) -> Thing:
    """The thing where it is now (cans may have moved)."""
    return can_thing(t.can, w.cans[t.can]) if t.can is not None and t.can in w.cans else t


def _candidates(v: dict[str, str], path: str, w: WorldState) -> list[Thing]:
    cls, color, mark = v[path + "class"], v[path + "color"], v[path + "mark"]
    if cls in ("robot", "gripper"):
        if w.pose is None:
            raise Refusal("not_found", "robot position unknown")
        return [body_thing(cls, w.pose)]
    if cls == "can":
        if mark != "_":
            raise MeaningError(f"a can has no mark '{mark}'")
        return [can_thing(k, xy) for k, xy in sorted(w.cans.items()) if color in ("_", CAN_COLORS[k])]
    if color != "_":
        raise MeaningError(f"a {cls} has no color")
    known = [t for t in PLACES if t.cls == cls]
    if not known:
        raise MeaningError(f"no {cls} on the table")
    marks = {t.mark for t in known}
    if mark != "_" and mark not in marks:
        raise MeaningError(f"a {cls} has no mark '{mark}'")
    return [t for t in known if mark in ("_", t.mark)]


def find(v: dict[str, str], path: str, w: WorldState) -> Thing:
    """The one thing a <Thing> or <Object> block describes. path ends with '.'. Raises Refusal."""
    cls, sel = v[path + "class"], v[path + "selection"]
    if cls == "_":
        raise MeaningError(f"{path[:-1]}: class missing")
    part_point(can_thing(0, (0, 0)) if cls == "can" else Thing(cls, (0, 0), normal=(1.0, 0.0) if cls in (
        "goal", "rail") else None), v[path + "part"])                          # raises if the class has no such part
    cand = _candidates(v, path, w)
    name = " ".join(x for x in (v[path + "color"], cls, v[path + "mark"]) if x != "_")
    rel = v.get(path + "place.relation", "_")
    if rel != "_":
        anchor = find(v, path + "place.anchor.", w)
        f = view(anchor, v[path + "place.perspective"], w.pose)
        dist = _dist(v[path + "place.distance"])
        if dist == "_" and cls == "can" and rel != "in":        # "left of the red can" means near it (user 2026-12-22)
            dist = "near"
        scored = []
        for t in cand:
            if t == anchor or (t.can is not None and t.can == anchor.can):
                continue
            unsure = max((w.sigma(c) for c in (t.can, anchor.can) if c is not None), default=0.0)
            m = margin(t.xy, t.radius, rel, dist, anchor, f)
            if m >= 0 or -m < unsure:
                scored.append((t, m))
        cand = [t for t, _ in scored]
        if len(cand) == 1 and scored[0][1] < 0:
            raise Refusal("ambiguous", f"{name}: only a borderline match", tuple(cand))
        if cls != "can" and len(cand) > 1 and sel == "_":       # fixed places: the one closest to the anchor is meant
            cand = _closest(cand, anchor.xy)
    if not cand:
        raise Refusal("not_found", f"no {name} matches")
    if len(cand) > 1 and sel != "_":
        if w.pose is None:
            raise Refusal("not_found", "robot position unknown")
        d = {t: math.hypot(t.xy[0] - w.pose[0], t.xy[1] - w.pose[1]) for t in cand}
        best = (min if sel == "nearest" else max)(d.values())
        cand = [t for t in cand if abs(d[t] - best) <= TIE_M]
    if len(cand) > 1:
        raise Refusal("ambiguous", f"{len(cand)} things match '{name}'", tuple(cand))
    return cand[0]


def _closest(cand: list[Thing], xy: XY) -> list[Thing]:
    d = {t: math.hypot(t.xy[0] - xy[0], t.xy[1] - xy[1]) for t in cand}
    best = min(d.values())
    return [t for t in cand if d[t] - best <= TIE_M]


# -- where to? ---------------------------------------------------------------------------------------------------------
def _on_table(p: XY, r: float) -> bool:
    return abs(p[0]) <= TABLE_X - r + 1e-6 and abs(p[1]) <= TABLE_Y - r + 1e-6


def _more_room(w: WorldState) -> float:
    """How far (m, up to RELEASE_MORE_M) there is room behind the robot; 0: not further than RELEASE_BACK_M.
    The rail must be clear even if the map is off. Another can may be touched now and then: the can that was brought stays
    at the goal more often (the user's decision 2026-12-31, wiki/20 13.52)."""
    x, y, th = w.pose
    room = 0.0
    for cm in range(round(RELEASE_BACK_M * 100), round(RELEASE_MORE_M * 100) + 1):
        back = (x - cm / 100 * math.cos(th), y - cm / 100 * math.sin(th))
        if not _on_table(back, ROBOT_R + w.pose_sigma) or any(
                math.hypot(back[0] - c[0], back[1] - c[1]) < ROBOT_R + CAN_R
                for k, c in w.cans.items() if k != w.carried):
            break
        room = cm / 100
    return room


def _free(p: XY, r: float, w: WorldState, skip: tuple) -> bool:
    return _on_table(p, r) and all(math.hypot(p[0] - x, p[1] - y) >= r + CAN_R
                                   for k, (x, y) in w.cans.items() if k not in skip)


def _goal(v: dict[str, str], w: WorldState) -> tuple[Goal, str]:
    """Target block -> relation with resolved anchors, plus the named part."""
    rel, anchor = v["target.relation"], find(v, "target.anchor.", w)
    a2 = find(v, "target.anchor2.", w) if rel == "between" else None
    part = v["target.anchor.part"]
    dist = _dist(v["target.distance"])
    if dist == "_" and rel not in ("in", "between"):
        dist = "near"
    if anchor.cls == "gripper" and rel == "in":
        raise MeaningError("use GRAB to get something into the gripper")
    f = view(anchor, v["target.perspective"], w.pose)
    return Goal(rel, dist, anchor, f, a2, whole=part == "_"), part


def _place(g: Goal, part: str, subject: str, start: XY, w: WorldState, can: int | None) -> tuple[Goal, XY, float | None]:
    """Reachable target point for the subject; for the gripper also the body heading."""
    r = {"can": CAN_R, "gripper": GRIPPER_R, "robot": ROBOT_REACH}[subject]
    a = g.anchor
    if a.heading is not None:                                   # path: from the subject's own position
        if g.relation not in ("in_front_of", "behind", "left_of", "right_of"):
            raise MeaningError(f"'{g.relation}' relative to the robot is no path")
        d = {"contact": 0.0, "near": 0.10}.get(g.distance, g.distance)
        s = side(g.relation, g.f, True)
        pts = [(start[0] + s[0] * d, start[1] + s[1] * d)]
        g = Goal("point", anchor=Thing("point", pts[0]))
    else:
        margin(start, r, g.relation, g.distance, a, g.f, g.anchor2)     # raises MeaningError for impossible relations
        pts = targets(g.relation, g.distance, a, g.f, r, start, part, g.anchor2)
        if not g.whole:                                         # named part: only places close to it will do
            g = Goal(g.relation, g.distance, Thing("point", pts[0]), g.f, whole=False)
            pts = [p for p in pts if math.dist(p, pts[0]) <= POINT_TOL]
    if subject == "can":
        for p in pts:
            if _free(p, CAN_R, w, (can,)):
                return g, p, None
    for p in pts if subject != "can" else ():
        yaw, body = None, p
        if subject == "gripper":
            if a.heading is not None:
                yaw = a.heading
            else:
                yaw = math.atan2(a.xy[1] - p[1], a.xy[0] - p[0]) if g.anchor2 is None else math.atan2(
                    p[1] - w.pose[1], p[0] - w.pose[0])
                if a.normal:
                    yaw = math.atan2(a.normal[1], a.normal[0])
            body = (p[0] - GRIPPER_AHEAD * math.cos(yaw), p[1] - GRIPPER_AHEAD * math.sin(yaw))
            if not _on_table(p, 0.0):
                continue
        if _free(body, ROBOT_R, w, ()):
            return g, p, yaw
    raise Refusal("unreachable", "target is off the table or occupied")


def goal_margin(g: Goal, xy: XY, r: float, w: WorldState) -> float:
    if g.relation == "point" or not g.whole:
        return POINT_TOL - math.hypot(xy[0] - g.anchor.xy[0], xy[1] - g.anchor.xy[1])
    return margin(xy, r, g.relation, g.distance, _current(g.anchor, w), g.f,
                  _current(g.anchor2, w) if g.anchor2 else None)


def place_named(v: dict[str, str], can: int, w: WorldState) -> float:
    """Does the can stand where the target block of a statement says? >= 0: yes. Raises Refusal for an unknown anchor."""
    g, _ = _goal(v, w)
    return -math.inf if g.anchor.can == can else goal_margin(g, w.cans[can], CAN_R, w)


# -- command -> order --------------------------------------------------------------------------------------------------
def resolve(command: str | dict, w: WorldState, origin: str, next_command: str | dict | None = None,
            allow_small: bool = False) -> Order:
    """Raises GrammarError / MeaningError (bad sentence) or Refusal (cannot be done).

    origin is mandatory and never guessed: small-step commands are for humans only, unless the user releases them
    (allow_small). An agent that sends commands is 'llm', never 'human'."""
    v = parse(command) if isinstance(command, str) else command
    if "action" not in v:
        raise MeaningError("not a command")
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}")
    act, small = v["action"], is_small(v)
    base = dict(action=act, origin=origin, small=small, command=v)
    if act in ("STOP", "ORIENT"):                               # always possible, whatever the robot knows
        return Order(**base)
    if small and origin != "human" and not allow_small:
        raise Refusal("not_allowed", f"{act}: small-step commands are for humans only")
    avoid, unseen = (), False
    if given(v, "avoid"):
        try:
            t = find(v, "avoid.", w)
        except Refusal as e:                                    # delivering comes before sparing a can (user 2026-12-30)
            if e.reason != "not_found" or v["avoid.class"] != "can" or v["avoid.color"] == "_":
                raise
            avoid, unseen = (CAN_COLORS.index(v["avoid.color"]),), True
        else:
            if t.can is None:
                raise MeaningError("only cans can be avoided")
            avoid = (t.can,)
    base.update(avoid=avoid, avoid_unseen=unseen)

    if act == "SEARCH":                                         # no pose needed to look; without a colour all cans are meant
        if v["object.class"] != "can" or any(v[f"object.{k}"] != "_" for k in ("mark", "part", "selection", "place.relation")):
            raise MeaningError("SEARCH looks for a can of one colour or for all cans, nothing more yet")
        if avoid:
            raise MeaningError("SEARCH stays on the spot, write _ as avoid")
        if w.carried is not None:
            raise Refusal("precondition", "turning on the spot loses the can in the gripper")
        c = v["object.color"]
        return Order(**base, can=None if c == "_" else CAN_COLORS.index(c))

    if act == "GRAB":
        if w.carried is not None:
            raise Refusal("precondition", "gripper is not empty")
        t = find(v, "object.", w)
        if t.can is None:
            raise MeaningError(f"a {t.cls} cannot be grabbed")
        if t.can in avoid:
            raise MeaningError("object and avoid are the same can")
        return Order(**base, subject="can", can=t.can, target_xy=t.xy, hint_xy=_hint(next_command, t, w))

    if act in ("TRANSPORT", "RELEASE"):
        if w.carried is None:
            raise Refusal("precondition", "gripper is empty")
        if given(v, "object"):
            if v["object.class"] != "can":
                raise MeaningError("only cans can be carried")
            # The one in the gripper need not be on the map: it may have been grabbed on sight, and "not found" with the can in the
            # gripper sent the LLM off to look for it (wiki/20 13.48).
            only_color = [k for k in v if k.startswith("object.") and v[k] != "_"] == ["object.class", "object.color"]
            if not (only_color and v["object.color"] == CAN_COLORS[w.carried]) and find(v, "object.", w).can != w.carried:
                raise Refusal("precondition", "another can is in the gripper")
        if w.carried in avoid:
            raise MeaningError("the can in the gripper cannot be avoided, write _ as avoid")
        if w.pose is None and act == "RELEASE":             # setting down needs no position, and ORIENT with the can would lose it
            return Order(**base, subject="can", can=w.carried)
        if w.pose is None:
            raise Refusal("not_found", "robot position unknown")
        if act == "RELEASE":
            x, y, th = w.pose
            back = (x - RELEASE_BACK_M * math.cos(th), y - RELEASE_BACK_M * math.sin(th))
            # A can only counts if it is in the way for sure: next to the goal the map is 6-18 cm off and blocked 3 of 27
            # releases with room behind (sim 2026-12-23). Refusing leaves the robot standing there with the can.
            sure = {k: c for k, c in w.cans.items() if k != w.carried
                    and math.hypot(back[0] - c[0], back[1] - c[1]) + w.sigma(k) + w.pose_sigma < ROBOT_R + CAN_R}
            if sure or not _on_table(back, ROBOT_R):
                raise Refusal("unreachable", "no room behind the robot")
            return Order(**base, subject="can", can=w.carried, room_m=_more_room(w))
        g, part = _goal(v, w)
        if w.carried in [t.can for t in (g.anchor, g.anchor2) if t is not None and t.can is not None]:
            raise MeaningError("the target refers to the carried can itself")
        g, xy, _ = _place(g, part, "can", _carried_xy(w), w, w.carried)
        return Order(**base, subject="can", can=w.carried, target_xy=xy, goal=g,
                     tol_m=max(0.0, goal_margin(g, xy, CAN_R, w)))

    if w.pose is None:
        raise Refusal("not_found", "robot position unknown")
    if act == "GO":
        if w.carried is not None:
            raise Refusal("precondition", "GO with a can in the gripper: use TRANSPORT or RELEASE first")
        subject = "gripper" if v["object.class"] == "gripper" else "robot"
        me = body_thing(subject, w.pose)
        g, part = _goal(v, w)
        g, xy, yaw = _place(g, part, subject, me.xy, w, None)
        return Order(**base, subject=subject, target_xy=xy, target_yaw=yaw, goal=g,
                     tol_m=max(0.0, goal_margin(g, xy, me.radius, w)))

    g, part = _goal(v, w)                                       # FACE, LOOK
    if g.anchor.heading is not None:
        s = side(g.relation, g.f, True)
        aim = (w.pose[0] + s[0], w.pose[1] + s[1])
    elif g.relation == "at" and v["target.distance"] == "_":
        aim = part_point(g.anchor, part)
    else:
        aim = targets(g.relation, g.distance, g.anchor, g.f, 0.0, w.pose[:2], part, g.anchor2)[0]
    return Order(**base, target_xy=aim, target_yaw=math.atan2(aim[1] - w.pose[1], aim[0] - w.pose[0]))


def _carried_xy(w: WorldState) -> XY:
    """The carried can, limited to the table: a can cannot be behind a rail. While the robot pushes against the goal board
    its legs keep walking and the map drifts out of the table (live 2026-12-23: up to 0.38 m)."""
    x, y = body_thing("gripper", w.pose).xy
    lx, ly = TABLE_X - CAN_R, TABLE_Y - CAN_R
    return (min(max(x, -lx), lx), min(max(y, -ly), ly))


def _hint(next_command, t: Thing, w: WorldState) -> XY | None:
    """Target of a following TRANSPORT of the same can. Only a hint: anything unclear gives None."""
    if next_command is None:
        return None
    try:
        v = parse(next_command) if isinstance(next_command, str) else next_command
        if v.get("action") != "TRANSPORT" or v["target.anchor.class"] in ("robot", "gripper"):
            return None
        if given(v, "object") and find(v, "object.", w).can != t.can:
            return None
        g, part = _goal(v, w)
        return _place(g, part, "can", t.xy, w, t.can)[1]
    except (ValueError, Refusal):
        return None


# -- order fulfilled? --------------------------------------------------------------------------------------------------
def check(o: Order, w: WorldState) -> Verdict:
    """Is the statement behind the order true now, judged by the robot's own map?"""
    if o.action == "STOP":
        return Verdict(True, True, math.inf)
    if o.action == "ORIENT":
        return Verdict(w.pose is not None, True, math.inf)
    if o.action == "SEARCH":
        return Verdict(bool(w.seen) if o.can is None else o.can in w.seen, True, math.inf)
    if o.action == "GRAB":
        return Verdict(w.carried == o.can, True, math.inf)
    if o.action == "RELEASE":
        return Verdict(w.carried is None, True, math.inf)
    if w.pose is None:
        return Verdict(False, False, -math.inf)
    if o.action in ("FACE", "LOOK"):
        yaw = w.pose[2] + (math.radians(w.head_pan_deg) if o.action == "LOOK" else 0.0)
        e = math.atan2(o.target_xy[1] - w.pose[1], o.target_xy[0] - w.pose[0]) - yaw
        m = FACE_TOL_DEG - abs(math.degrees(math.atan2(math.sin(e), math.cos(e))))
        return Verdict(m >= 0, abs(m) >= w.yaw_sigma_deg, m)
    if o.action == "TRANSPORT":
        if w.carried != o.can:                                  # wiki concept: afterwards still in the gripper
            return Verdict(False, True, -math.inf)
        xy, r = _carried_xy(w), CAN_R
    else:
        me = body_thing(o.subject, w.pose)
        xy, r = me.xy, me.radius
    m = goal_margin(o.goal, xy, r, w)
    sig = max([w.pose_sigma] + [w.sigma(t.can) for t in (o.goal.anchor, o.goal.anchor2) if t and t.can is not None])
    return Verdict(m >= 0, abs(m) >= sig, m)
