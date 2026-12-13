"""Home phase steered by the overhead camera (user 2026-12-13): the home way is a service, not a skill.

The capture phase keeps its rule (head camera only, the overhead camera only measures). In the home phase the overhead
camera may steer (user decision 2026-12-13): with cans anywhere on the table the goal-based homing FSM fought the can
guard (live: 58 guard fires, 25 cm off; sim home_scatter 33-38 % home), while walking straight to the midpoint with the
true pose gets home in 98 % (sim oracle).

One action per step from the overhead state (robot pose, can positions; world frame, Tor A at x = -0.75):
    lost      no robot pose: STOP (the robot waits for the marker)
    free      a can in front of the body (robot frame 0.05 < x < 0.20, |y| < 0.08): BACKWARD, at most back_max in a row
    sweep     about to turn on the spot with a can within sweep_m of the body centre, or within sweep_front_m on the
              side the pusher wires and front legs swing to: step away first (BACKWARD if it is ahead, FORWARD if behind)
    detour    a can closer than clear_m to the straight line to the midpoint: head for a waypoint beside it
              (detour_m from the can, on the side away from the line), then on to the midpoint
    steer     bearing error > turn_deg: turn on the spot; > arc_deg: arc; else FORWARD
    arrive    within tol_m of the midpoint: turn to face goal B (the goal not of the task, as the home FSM), STOP
              within tol_deg
"""

from __future__ import annotations

from dataclasses import dataclass
import math

STOP, FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT, ARC_LEFT, ARC_RIGHT = 0, 1, 2, 3, 4, 5, 6
GOALS_XY = ((-0.75, 0.0), (0.75, 0.0))
LIMIT_X, LIMIT_Y = 0.45, 0.22     # waypoints stay clear of rails and goal posts (wall_near stops FORWARD)


@dataclass
class HomeOverheadParams:
    tol_m: float = 0.05         # arrived; facing goal B may drift up to 2.5 x tol_m before it walks again
    tol_deg: float = 10.0
    turn_deg: float = 25.0
    arc_deg: float = 10.0
    clear_m: float = 0.17       # can centre to the walking line: body half width 0.11 + can radius 0.033 + margin
    detour_m: float = 0.25
    wp_tol_m: float = 0.06
    sweep_m: float = 0.17       # turning on the spot sweeps body and legs to ~0.13 m (+ can radius), either way
    sweep_front_m: float = 0.24  # pusher wires (tips at 0.175 m) and front legs: only when turning towards the can
    stall_steps: int = 3
    back_max: int = 6


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_robot(pose, p):
    x, y, yaw = pose
    dx, dy = p[0] - x, p[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def _seg(p, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2))
    return math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy), t


class HomeOverhead:
    def __init__(self, target_goal: int, params: HomeOverheadParams | None = None):
        self.p = params or HomeOverheadParams()
        self.face = GOALS_XY[1 - target_goal]
        self.backs = 0
        self.wp: tuple[float, float] | None = None
        self.why = ""
        self.last = None
        self.arrived = False
        self.stall = 0
        self.escape: list[int] = []

    def _blocking(self, a, b, cans, skip=()):
        best = None
        for k, c in enumerate(cans):
            if c is None or k in skip:
                continue
            d, t = _seg(c, a, b)
            if d < self.p.clear_m and 0.0 < t and math.hypot(c[0] - a[0], c[1] - a[1]) > 0.08:
                dist = math.hypot(c[0] - a[0], c[1] - a[1])
                if best is None or dist < best[1]:
                    best = (k, dist)
        return None if best is None else best[0]

    def _waypoint(self, pose, goal, cans):
        k = self._blocking(pose[:2], goal, cans)
        if k is None:
            return None
        c = cans[k]
        vx, vy = goal[0] - pose[0], goal[1] - pose[1]
        L = math.hypot(vx, vy) or 1.0
        nx, ny = -vy / L, vx / L                           # left of the walking line
        side = -1.0 if (c[0] - pose[0]) * nx + (c[1] - pose[1]) * ny > 0 else 1.0   # pass on the other side
        best = None
        for s in (side, -side):
            for dm in (self.p.detour_m, self.p.detour_m + 0.08):
                w = (c[0] + s * dm * nx, c[1] + s * dm * ny)
                w = (max(-LIMIT_X, min(LIMIT_X, w[0])), max(-LIMIT_Y, min(LIMIT_Y, w[1])))   # rail: squeeze in
                if math.hypot(w[0] - c[0], w[1] - c[1]) < self.p.clear_m:
                    continue
                bad = (self._blocking(pose[:2], w, cans) is not None) + (self._blocking(w, goal, cans) is not None)
                if best is None or bad < best[0]:
                    best = (bad, w)
            if best is not None and best[0] == 0:
                break
        return None if best is None else best[1]

    def _steer(self, pose, pt):
        rx, ry = to_robot(pose, pt)
        e = math.degrees(math.atan2(ry, rx))
        if abs(e) > self.p.turn_deg:
            return TURN_LEFT if e > 0 else TURN_RIGHT
        if abs(e) > self.p.arc_deg:
            return ARC_LEFT if e > 0 else ARC_RIGHT
        return FORWARD

    def step(self, pose, cans) -> int:
        """pose (x, y, yaw rad) or None, cans [4] of (x, y) or None -> action."""
        if pose is None:
            self.why = "lost"
            return STOP
        if self.last is not None and self.last[0] in (FORWARD, ARC_LEFT, ARC_RIGHT):
            moved = math.hypot(pose[0] - self.last[1][0], pose[1] - self.last[1][1])
            self.stall = self.stall + 1 if moved < 0.005 else 0
            if self.stall >= self.p.stall_steps:      # blocked (wall_near shield, a rail): give up the waypoint
                self.wp, self.stall = None, 0
                # ... and leave the spot: live f05 run 4 stood 120 steps in the middle of the table because lamp glare
                # on the wood read as wall_near and the shield turned every ARC/FORWARD into STOP. Back off one step
                # turn two steps away from the bearing and walk two steps that way, so the next approach comes from
                # another spot and angle (TURN and BACKWARD always pass the shield).
                rx, ry = to_robot(pose, (0.0, 0.0))
                turn = TURN_RIGHT if math.atan2(ry, rx) > 0 else TURN_LEFT
                self.escape = [BACKWARD, turn, turn, FORWARD, FORWARD]
        if self.escape:
            act = self.escape.pop(0)
            self.why = "escape"
            self.last = (act, pose)
            return act
        act = self._step(pose, cans)
        self.last = (act, pose)
        return act

    def _step(self, pose, cans) -> int:
        rel = [to_robot(pose, c) if c is not None else None for c in cans]
        if any(r is not None and 0.05 < r[0] < 0.20 and abs(r[1]) < 0.08 for r in rel) and self.backs < self.p.back_max:
            self.backs += 1
            self.why = "free"
            return BACKWARD
        home = (0.0, 0.0)
        d = math.hypot(pose[0], pose[1])
        self.arrived = d <= self.p.tol_m * (2.5 if self.arrived else 1.0)   # turning on the spot drifts a few cm
        if self.arrived:
            self.wp = None
            e = _wrap(math.atan2(self.face[1] - pose[1], self.face[0] - pose[0]) - pose[2])
            if abs(math.degrees(e)) <= self.p.tol_deg + (6.0 if self.why == "done" else 0.0):   # overhead yaw jitters +-5 deg
                self.why = "done"
                return STOP
            act = TURN_LEFT if e > 0 else TURN_RIGHT
            self.why = "face"
        else:
            if self.wp is not None and math.hypot(self.wp[0] - pose[0], self.wp[1] - pose[1]) < self.p.wp_tol_m:
                self.wp = None
            if self.wp is None or self._blocking(pose[:2], self.wp, cans) is not None:
                self.wp = self._waypoint(pose, home, cans)
            pt = self.wp if self.wp is not None else home
            act = self._steer(pose, pt)
            self.why = "detour" if self.wp is not None else "steer"
        if act in (TURN_LEFT, TURN_RIGHT):
            sgn = 1.0 if act == TURN_LEFT else -1.0
            near = [r for r in rel if r is not None and (math.hypot(*r) < self.p.sweep_m or (
                r[0] > -0.02 and sgn * r[1] > 0 and math.hypot(*r) < self.p.sweep_front_m))]
            if near:
                self.why = "sweep"
                return BACKWARD if max(near, key=lambda r: -math.hypot(*r))[0] > 0 else FORWARD
        self.backs = 0 if act != BACKWARD else self.backs
        return act
