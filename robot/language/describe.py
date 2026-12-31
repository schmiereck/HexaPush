"""The robot's side of the conversation: statements about the world, answers and reports."""

from __future__ import annotations

import math

from .geometry import PLACES, MeaningError, Thing, body_thing, can_thing, gap, margin, view
from .grammar import fill, given, kind_of, parse, render
from .resolver import Order, Refusal, find, place_named, resolve
from .world import CAN_COLORS, WorldState

_GOALS = [t for t in PLACES if t.cls == "goal"]


def _object(t: Thing) -> dict[str, str]:
    out = {"object__class": t.cls, "object__mark": t.mark}
    if t.can is not None:
        out["object__color"] = CAN_COLORS[t.can]
    return out


def where(t: Thing, w: WorldState) -> dict[str, str]:
    """Target slots describing where a thing is: named area, then goal, then side of the nearest goal."""
    def tgt(rel, cls, dist="_", **kw):
        return {"target__relation": rel, "target__distance": dist, "target__anchor__class": cls} | {
            f"target__anchor__{k}": x for k, x in kw.items()}

    if t.can is not None and t.can == w.carried:
        return tgt("in", "gripper")
    g = min(_GOALS, key=lambda q: math.hypot(t.xy[0] - q.xy[0], t.xy[1] - q.xy[1]))
    movable = t.can is not None or t.heading is not None
    if movable:
        for c in (p for p in PLACES if p.cls == "corner"):
            if margin(t.xy, t.radius, "in", "_", c, (1.0, 0.0)) >= 0:
                return tgt("in", "corner", place__relation=_side(c, g), place__anchor__class="goal",
                           place__anchor__mark=g.mark)
        if margin(t.xy, t.radius, "in_front_of", "near", g, g.normal) >= 0:
            return tgt("in_front_of", "goal", "near", mark=g.mark)
        for k, xy in sorted(w.cans.items()):                    # one near neighbour, seen from the robot
            if k != t.can and w.pose is not None and t.heading is None and k != w.carried:
                a = can_thing(k, xy)
                f = view(a, "robot", w.pose)
                for rel in ("left_of", "right_of", "in_front_of", "behind"):
                    if margin(t.xy, t.radius, rel, "near", a, f) >= 0.05:
                        return tgt(rel, "can", "near", color=CAN_COLORS[k])
        return tgt("in", "half", place__relation="in_front_of", place__anchor__class="goal", place__anchor__mark=g.mark)
    if t.cls == "half":
        return tgt("in_front_of", "goal", mark=g.mark)
    return tgt(_side(t, g), "goal", mark=g.mark)


def _side(t: Thing, g: Thing) -> str:
    return "left_of" if margin(t.xy, 0.0, "left_of", "_", g, g.normal) >= 0 else "right_of"


def statement(t: Thing, w: WorldState) -> dict[str, str]:
    return fill("predicate", predicate="IS", **_object(t), **where(t, w))


def seen(cans, w: WorldState, status: str = "DONE") -> list[str]:
    """What SEARCH found: a report with the first can, a statement for every further one. SEEN: during this search."""
    st = [statement(can_thing(k, w.cans[k]), w) | {"predicate": "SEEN"} for k in sorted(cans)]
    return [report(status, "_", st[0])] + [render(s) for s in st[1:]]


def report(status: str, reason: str = "_", stmt: dict[str, str] | None = None) -> str:
    v = fill("status", status=status, reason=reason)
    if stmt:
        v |= {f"statement.{k}": x for k, x in stmt.items()}
    return render(v)


def success_statement(o: Order, w: WorldState) -> dict[str, str]:
    """The statement that is true after the order, in the sender's own words (concept §7)."""
    if o.action == "ORIENT":
        return statement(body_thing("robot", w.pose), w)
    if o.action == "RELEASE":
        return fill("predicate", predicate="IS", object__class="nothing", target__relation="in",
                    target__anchor__class="gripper")
    if o.action == "GRAB":
        return fill("predicate", predicate="IS", object__class="can", object__color=CAN_COLORS[o.can],
                    target__relation="in", target__anchor__class="gripper")
    if o.goal is not None and o.goal.relation == "point":       # a path has no place name: say where the subject is now
        t = can_thing(o.can, w.cans[o.can]) if o.can is not None else body_thing(o.subject, w.pose)
        return fill("predicate", predicate="IS", **_object(t), **(
            where(can_thing(-1, t.xy), w) if o.can is not None else where(t, w)))
    out = fill("predicate", predicate={"FACE": "FACES", "LOOK": "LOOKS"}.get(o.action, "IS"))
    out |= {k: x for k, x in o.command.items() if k.startswith("target.")}
    out["object.class"] = "can" if o.can is not None else o.subject
    if o.can is not None:
        out["object.color"] = CAN_COLORS[o.can]
    return out


def receive(text: str, w: WorldState, origin: str, next_text: str | None = None,
            allow_small: bool = False) -> tuple[Order | None, list[str]]:
    """One command in, (order, reports) out. Malformed sentences still raise GrammarError / MeaningError.

    RUNNING names the chosen can; an ambiguous command yields one report per candidate. A can to be avoided that is not on the
    map is reported in a second line, as a question: <RUNNING not_found <IS <can yellow ..> ?>>."""
    try:
        o = resolve(text, w, origin, next_text, allow_small)
    except Refusal as e:
        return None, [report("FAILED", e.reason, statement(t, w)) for t in e.candidates] or [report("FAILED", e.reason)]
    if o.action in ("STOP", "ORIENT", "SEARCH"):
        return o, [report("RUNNING")]
    t = can_thing(o.can, w.cans[o.can]) if o.can is not None and o.can in w.cans else body_thing("robot", w.pose)
    out = [report("RUNNING", "_", statement(t, w))]
    if o.avoid_unseen:
        target = {k: "?" for k in fill("predicate") if k.startswith("target.")}
        out.append(report("RUNNING", "not_found", fill("predicate", predicate="IS", object__class="can",
                                                       object__color=CAN_COLORS[o.avoid[0]]) | target))
    return o, out


def answer(question: str, w: WorldState) -> list[str]:
    """Statement with ? -> the same statement filled in, one line per match. Never empty: <FAILED not_found <..>> means "I know of
    none", <FAILED pose_unknown <..>> "I do not know where I am". IS is what the map says, SEEN only what is in the picture now."""
    v = parse(question)
    if kind_of(v) != "predicate" or "?" not in v.values():
        raise MeaningError("not a question")
    asked = {k: x for k, x in v.items() if x != "?"}
    no = lambda why: [report("FAILED", why, {k: "_" if x == "?" else x for k, x in v.items()})]  # noqa: E731
    pred, cls, color = v["predicate"], v["object.class"], v["object.color"]
    where_ = v["target.relation"] == "?"
    in_gripper = v["target.relation"] == "in" and v["target.anchor.class"] == "gripper"
    if pred == "IS" and in_gripper:
        if w.carried is None:
            return [render(fill("predicate", predicate="IS", object__class="nothing", target__relation="in",
                                target__anchor__class="gripper"))]
        return [render(fill("predicate", predicate="IS", object__class="can", object__color=CAN_COLORS[w.carried],
                            target__relation="in", target__anchor__class="gripper"))]
    if pred in ("IS", "SEEN") and cls == "can":
        if any(v[f"object.{k}"] != "_" for k in ("mark", "part", "selection", "place.relation")):
            raise MeaningError("ask for a can by its colour, or with ? for all cans")
        cans = [k for k in sorted(w.cans) if color in ("_", "?", CAN_COLORS[k]) and (pred == "IS" or k in w.seen)]
        if w.pose is None:
            return no("pose_unknown")
        if where_:
            return [render(statement(can_thing(k, w.cans[k]), w) | {"predicate": pred}) for k in cans] or no("not_found")
        if color == "?" and "?" not in {x for k, x in v.items() if k.startswith("target.")}:       # which can is there?
            try:
                cans = [k for k in cans if k != w.carried and place_named(v, k, w) >= 0]
            except Refusal as e:
                return no(e.reason)
            return [render({**v, "object.color": CAN_COLORS[k]}) for k in cans] or no("not_found")
    if cls == "robot" and v["target.relation"] == "at" and v["target.distance"] == "?" and len(asked) == len(v) - 1 and pred == "IS":
        if w.pose is None:
            return no("pose_unknown")
        try:
            t = find(v, "target.anchor.", w)
        except Refusal as e:
            return no(e.reason)
        me = body_thing("robot", w.pose)                        # free space in between, as in a command with a measure
        return [render({**v, "target.distance": f"{max(0, round(100 * gap(me.xy, me.radius, t)))}cm"})]
    if where_ and cls == "robot" and pred != "SEEN":
        if w.pose is None:
            return no("pose_unknown")
        if pred == "IS":
            return [render(statement(body_thing("robot", w.pose), w))]
        yaw = w.pose[2] + (math.radians(w.head_pan_deg) if pred == "LOOKS" else 0.0)
        things = [can_thing(k, xy) for k, xy in w.cans.items() if k != w.carried] + _GOALS
        off = lambda t: abs(math.remainder(math.atan2(t.xy[1] - w.pose[1], t.xy[0] - w.pose[0]) - yaw, math.tau))  # noqa: E731,E501
        t = min(things, key=off)
        kw = {"target__anchor__color": CAN_COLORS[t.can]} if t.can is not None else {"target__anchor__mark": t.mark}
        return [render(fill("predicate", predicate=pred, object__class="robot", target__relation="at",
                            target__anchor__class=t.cls, **kw))]
    raise MeaningError("this question is not supported yet")


__all__ = ["statement", "report", "seen", "success_statement", "receive", "answer", "where"]
