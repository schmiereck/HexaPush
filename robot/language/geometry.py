"""Table places and the single definition of every relation.

margin() says how clearly "subject REL anchor" holds: >= 0 true, < 0 false, the size is metres to the border. Filters,
success checks and descriptions all use it, so "bring it left of X" is done exactly when "it is left of X" is true.
targets() proposes points for which the relation holds, best first.

Frame (SPEC §1): goal A at -X, goal B at +X, counter-clockwise. Distances to things are measured edge to edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TABLE_X, TABLE_Y = 0.75, 0.40
CAN_R = 0.0375
GOAL_HALF = 0.105                   # A5 board, 0.21 m wide
GRIPPER_AHEAD = 0.135               # body centre -> middle of the pusher
GRIPPER_R = 0.04                    # middle of the pusher -> tips
ROBOT_REACH = 0.175                 # body centre -> pusher tips
ROBOT_R = 0.11                      # half width with legs

NEAR_AIM, NEAR_MAX = 0.10, 0.20     # near: aim / still true up to
GOAL_AIM, GOAL_MAX = 0.05, 0.10     # near a goal (user 2026-12-22: 5 cm, accepted up to 10 cm)
CORNER_MAX = 0.05                   # in a corner: gap to both rails
CONTACT_MAX = 0.03
MEASURE_TOL = 0.05
POINT_TOL = 0.05
BETWEEN_TOL = 0.08
FACE_TOL_DEG = 12.0

XY = tuple[float, float]


class MeaningError(ValueError):
    """Well-formed, but makes no sense on this table; goes straight back to the sender like a GrammarError."""


@dataclass(frozen=True)
class Thing:
    cls: str
    xy: XY
    can: int | None = None
    mark: str = "_"
    normal: XY | None = None        # from the field onto the thing: it has a front
    half: float = 0.0               # half length along the wall
    hx: float = 0.0                 # half extents of an area
    hy: float = 0.0
    radius: float = 0.0
    heading: float | None = None    # robot / gripper


def _places() -> tuple[Thing, ...]:
    out = []
    for s, m in ((-1, "A"), (1, "B")):
        out.append(Thing("goal", (s * TABLE_X, 0.0), mark=m, normal=(float(s), 0.0), half=GOAL_HALF))
        out.append(Thing("half", (s * TABLE_X / 2, 0.0), hx=TABLE_X / 2, hy=TABLE_Y))
        out.append(Thing("rail", (0.0, s * TABLE_Y), mark="long", normal=(0.0, float(s)), half=TABLE_X))
        for q in (-1, 1):
            out.append(Thing("rail", (s * TABLE_X, q * (GOAL_HALF + TABLE_Y) / 2), mark="short",
                             normal=(float(s), 0.0), half=(TABLE_Y - GOAL_HALF) / 2))
            out.append(Thing("corner", (s * TABLE_X, q * TABLE_Y)))
    out.append(Thing("field", (0.0, 0.0), hx=TABLE_X, hy=TABLE_Y))
    return tuple(out)


PLACES = _places()


def can_thing(k: int, xy: XY) -> Thing:
    return Thing("can", (float(xy[0]), float(xy[1])), can=k, radius=CAN_R)


def body_thing(cls: str, pose) -> Thing:
    x, y, th = pose
    if cls == "gripper":
        return Thing("gripper", (x + GRIPPER_AHEAD * math.cos(th), y + GRIPPER_AHEAD * math.sin(th)),
                     radius=GRIPPER_R, heading=th)
    return Thing("robot", (x, y), radius=ROBOT_REACH, heading=th)


# -- directions --------------------------------------------------------------------------------------------------------
def view(t: Thing, perspective: str, pose) -> XY:
    """Unit vector from the viewer onto the thing ('behind')."""
    if t.heading is not None:                       # own axes: behind is against the heading
        return (-math.cos(t.heading), -math.sin(t.heading))
    if perspective == "_":
        perspective = "frontal" if t.normal else "robot"
    if perspective == "map":
        return (-1.0, 0.0)
    if perspective == "frontal":
        if t.normal is None:
            raise MeaningError(f"{t.cls} has no front, use perspective robot or map")
        return t.normal
    if pose is None:
        raise MeaningError("perspective robot needs a known robot position")
    dx, dy = t.xy[0] - pose[0], t.xy[1] - pose[1]
    d = math.hypot(dx, dy)
    return (dx / d, dy / d) if d > 1e-6 else (math.cos(pose[2]), math.sin(pose[2]))


def side(rel: str, f: XY, own_axes: bool = False) -> XY:
    if own_axes and rel in ("left_of", "right_of"):
        rel = "right_of" if rel == "left_of" else "left_of"     # f points backwards here
    return {"behind": f, "in_front_of": (-f[0], -f[1]), "left_of": (-f[1], f[0]), "right_of": (f[1], -f[0])}[rel]


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1]


# -- distances ---------------------------------------------------------------------------------------------------------
def gap(p: XY, rs: float, t: Thing) -> float:
    """Edge-to-edge distance between a subject of radius rs at p and the thing."""
    dx, dy = p[0] - t.xy[0], p[1] - t.xy[1]
    if t.normal:
        along = abs(_dot((dx, dy), (-t.normal[1], t.normal[0])))
        return math.hypot(max(0.0, along - t.half), _dot((dx, dy), t.normal)) - rs
    if t.cls == "corner":
        return max(abs(dx), abs(dy)) - rs
    if t.hx:
        return max(0.0, math.hypot(max(0.0, abs(dx) - t.hx), max(0.0, abs(dy) - t.hy)) - rs)
    return math.hypot(dx, dy) - t.radius - rs


def _gap_margin(g: float, dist: str | float, t: Thing) -> float:
    if dist == "_":
        return math.inf
    if dist == "contact":
        return CONTACT_MAX - g
    if dist == "near":
        return (GOAL_MAX if t.cls == "goal" else NEAR_MAX) - g
    return MEASURE_TOL - abs(g - dist)


def margin(p: XY, rs: float, rel: str, dist: str | float, t: Thing, f: XY, t2: Thing | None = None) -> float:
    dx, dy = p[0] - t.xy[0], p[1] - t.xy[1]
    if rel in ("on", "under"):
        raise MeaningError(f"'{rel}' is not possible on the table")
    if rel == "between":
        mid = ((t.xy[0] + t2.xy[0]) / 2, (t.xy[1] + t2.xy[1]) / 2)
        return BETWEEN_TOL - math.hypot(p[0] - mid[0], p[1] - mid[1])
    if rel == "in":
        if t.cls == "corner":
            return CORNER_MAX - gap(p, rs, t)
        if t.hx:
            return min(t.hx - abs(dx), t.hy - abs(dy))
        if t.cls == "goal":
            raise MeaningError("a goal has no inside, use 'in_front_of near'")
        raise MeaningError(f"nothing can be in a {t.cls}")
    if t.hx and rel != "at":
        raise MeaningError(f"'{rel}' of a {t.cls} is not defined, use 'in'")
    m = _gap_margin(gap(p, rs, t), dist, t)
    if rel == "at":
        return m if m < math.inf else NEAR_MAX - gap(p, rs, t)
    if rel == "beside":
        along, across = _dot((dx, dy), f), _dot((dx, dy), side("left_of", f))
        return min(m, abs(across) - abs(along))
    out = min(m, _dot((dx, dy), side(rel, f, t.heading is not None)))
    if rel == "in_front_of" and t.normal and dist != "_":       # a distance in front of a board: also within its width
        out = min(out, t.half - abs(_dot((dx, dy), (-t.normal[1], t.normal[0]))))
    return out


# -- target points -----------------------------------------------------------------------------------------------------
def part_point(t: Thing, part: str) -> XY:
    if part in ("_", "middle"):
        return t.xy
    if part in ("left_end", "right_end") and t.normal:
        s = side("left_of" if part == "left_end" else "right_of", t.normal)
        L = max(0.0, t.half - 0.05)
        return (t.xy[0] + s[0] * L, t.xy[1] + s[1] * L)
    raise MeaningError(f"{t.cls} has no part '{part}'")


def _rot(v: XY, deg: float) -> XY:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def targets(rel: str, dist: str | float, t: Thing, f: XY, rs: float, start: XY, part: str = "_",
            t2: Thing | None = None) -> list[XY]:
    """Points where 'subject REL thing' holds, best first. start: where the subject is now."""
    near_start = lambda p: math.hypot(p[0] - start[0], p[1] - start[1])        # noqa: E731
    aim = {"contact": 0.0, "near": GOAL_AIM if t.cls == "goal" else NEAR_AIM}.get(dist, dist)
    if dist == "_":
        aim = GOAL_AIM if t.cls == "goal" else NEAR_AIM
    base = part_point(t, part)
    if rel == "between":
        return [((t.xy[0] + t2.xy[0]) / 2, (t.xy[1] + t2.xy[1]) / 2)]
    if t.cls == "corner" and rel in ("in", "at"):
        off = rs + (0.0 if rel == "in" or dist == "_" else aim)
        return [(t.xy[0] - math.copysign(off, t.xy[0]), t.xy[1] - math.copysign(off, t.xy[1]))]
    if rel in ("in", "at") and t.hx:
        lx, ly = max(0.0, t.hx - rs - 0.02), max(0.0, t.hy - rs - 0.02)
        inside = (min(max(start[0], t.xy[0] - lx), t.xy[0] + lx), min(max(start[1], t.xy[1] - ly), t.xy[1] + ly))
        return [t.xy] if part == "middle" else [inside, t.xy]
    if rel == "in":
        margin(t.xy, rs, rel, dist, t, f)                       # raises the matching MeaningError
    if t.normal and rel in ("in_front_of", "at"):
        along = (-t.normal[1], t.normal[0])
        if t.cls == "rail" and part == "_":                     # no part named: closest piece of the rail
            s = _dot((start[0] - t.xy[0], start[1] - t.xy[1]), along)
            lim = max(0.0, t.half - rs)
            s = min(max(s, -lim), lim)
            base = (t.xy[0] + along[0] * s, t.xy[1] + along[1] * s)
        off = sorted((i * 0.015 for i in range(-6, 7)), key=lambda o: (round(abs(o), 4), near_start(
            (base[0] + along[0] * o, base[1] + along[1] * o))))
        back = rs + aim
        return [(base[0] - t.normal[0] * back + along[0] * o, base[1] - t.normal[1] * back + along[1] * o) for o in off]
    if t.normal and rel in ("left_of", "right_of", "beside"):
        dirs = [side(r, f) for r in (("left_of", "right_of") if rel == "beside" else (rel,))]
        d, back = t.half + aim + rs, rs + 0.01
        pts = [(t.xy[0] + s[0] * d - t.normal[0] * back, t.xy[1] + s[1] * d - t.normal[1] * back) for s in dirs]
        return sorted(pts, key=near_start)
    d = t.radius + aim + rs
    if rel == "at":
        return sorted(((t.xy[0] + d * math.cos(a * math.pi / 8), t.xy[1] + d * math.sin(a * math.pi / 8))
                       for a in range(16)), key=near_start)
    own = t.heading is not None
    dirs = [side(r, f, own) for r in (("left_of", "right_of") if rel == "beside" else (rel,))]
    pts = [[(t.xy[0] + d * v[0], t.xy[1] + d * v[1]) for v in (_rot(s, a) for s in dirs)] for a in (0, 15, -15, 30, -30)]
    return [p for ring in pts for p in sorted(ring, key=near_start)]
