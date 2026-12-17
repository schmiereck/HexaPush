"""E3b task experts (SPEC v0.3 §7.3, wiki/19 §3): read only E3aState + CaptureState + task, emit one Subgoal per step.

Shared helpers: localisation (scan until the pose is anchored, look at a goal when the pose sd grows), detour waypoints
around cans that are locked (not released) on the straight line, homing to the table midpoint facing goal B.

SingleCanToGoal (expert 1, HexaPush task: target can = task // 2, goal = task % 2):
    localize -> search (target not in the map: scan) -> [align_behind on the line goal -> can, push_to_goal only]
    -> capture (released = target, walk through it until the pixel bit / votes confirm) -> [push_goal]
    -> release (back off release_steps) -> home (0, 0), facing goal B (the other goal), then hold
    push_to_goal=False is today's live task 0 (capture, release, home).
PushToPoint (expert 2): the same capture, then push the can to a table point (default the midpoint) and release there.
Both use the unchanged E2 / E1 / E3a below them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import (LOOK_GOAL_A, LOOK_NONE, LOOK_SCAN, MAUL_NONE, CaptureState, E3aState, Subgoal, to_body,
                        wrap)


@dataclass
class ExpertParams:
    look_sigma: float = 0.12       # pose sd (m) above which ...
    look_after: int = 10           # ... and this many steps without a goal fix: look at the nearer goal
    look_max: int = 14             # up to ~180 deg of body turn; a look is finished by a goal fix or this limit
    look_cooldown: int = 20        # steps after a look before the next one (no look <-> steer ping-pong)
    clear_m: float = 0.17          # can centre to the walking line (body half width 0.11 + can radius + margin)
    detour_m: float = 0.25
    wp_tol_m: float = 0.06
    behind_m: float = 0.25
    behind_ok_deg: float = 60.0
    release_steps: int = 3
    home_tol_m: float = 0.06
    home_tol_deg: float = 10.0      # sim 40 ep.: 12 -> 8 deg lifts home ok 0.30 -> 0.42 (scatter); live vs2: a turn step
                                    # is ~16 deg, 8 deg pendles -> 10 (above half a live step, architect 2026-12-17)
    look_sigma_home: float = 0.20   # home phase: look only when the pose is this uncertain (live vs2: 80 deg away)
    look_home_face: bool = True     # allow the look while facing the goal at home: live vs2 it turned the body ~80 deg
                                    # away, but sim_s1_v6 home_b ok 0.25 -> 0.125 without it; kept until the
                                    # realistic sim decides
    push_tol_m: float = 0.10
    limit_x: float = 0.45          # waypoints stay clear of rails and goal posts
    limit_y: float = 0.22


def _seg_dist(p, a, b):
    ab = np.asarray(b) - a
    t = float(np.clip(np.dot(np.asarray(p) - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
    return float(np.hypot(*(np.asarray(p) - a - t * ab))), t


class _Base:
    def __init__(self, task: int, params: ExpertParams | None = None):
        self.task, self.p = int(task), params or ExpertParams()
        self.tc, self.tg = self.task // 2, self.task % 2
        self.phase = "localize"
        self.looking = 0
        self.cool = 0
        self.release_left = 0
        self.wp = None

    # -- shared pieces ------------------------------------------------------------------------------------------------
    def _look(self, st: E3aState) -> Subgoal | None:
        p = self.p
        if not st.pose_valid:
            return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="localize")
        self.cool = max(0, self.cool - 1)
        # while walking at a target in view the body-frame bearing steers, not the world pose: no look there
        # never while facing the goal at home (home_face): the look turns the body ~80 deg away (live vs2)
        no_look = ("capture", "detour", "search", "localize") + (() if p.look_home_face else ("home_face",))
        world = (self.phase not in no_look
                 or ((p.look_home_face or self.phase != "home_face") and st.can_age_steps[self.tc] > 0))
        sigma_min = p.look_sigma_home if self.phase.startswith("home") else p.look_sigma
        if (world and self.looking == 0 and self.cool == 0 and st.sigma_pos > sigma_min
                and st.steps_since_goal_fix >= p.look_after):
            self.looking = p.look_max
        if self.looking and st.steps_since_goal_fix == 0:
            self.looking, self.cool = 0, p.look_cooldown
        if self.looking:
            self.looking -= 1
            if self.looking == 0:
                self.cool = p.look_cooldown
            x, y, _ = st.pose_xy_yaw
            g = int(np.argmin([math.hypot(gx - x, gy - y) for gx, gy in st.goals_world_xy]))
            return Subgoal(np.zeros(2), look_target=LOOK_GOAL_A + g, phase_tag="look")
        return None

    def _route(self, st: E3aState, goal_xy, locked: list[int]):
        """Next point towards goal_xy: a waypoint beside the first locked can near the straight line, else the goal."""
        p = self.p
        pos = np.asarray(st.pose_xy_yaw[:2])
        if self.wp is not None and math.hypot(*(self.wp - pos)) < p.wp_tol_m:
            self.wp = None
        if self.wp is not None:                        # keep a waypoint until reached or given up (E1 escape)
            return self.wp, "detour"
        tgt = np.asarray(goal_xy, float)
        best = None
        for k in locked:
            if not st.can_known[k]:
                continue
            c = st.cans_world_xy[k]
            d, t = _seg_dist(c, pos, tgt)
            if d < p.clear_m and 0.0 < t < 1.0 and math.hypot(*(c - pos)) > 0.08:
                if best is None or t < best[0]:
                    best = (t, c)
        if best is None:
            return tgt, "direct"
        c = best[1]
        wp = self._waypoint(st, pos, tgt, c, locked)
        if wp is None:
            return tgt, "direct"
        self.wp = wp
        return wp, "detour"

    def _blocked(self, st, a, b, locked) -> int:
        n = 0
        for k in locked:
            if st.can_known[k]:
                d, t = _seg_dist(st.cans_world_xy[k], a, b)
                n += d < self.p.clear_m and 0.0 < t < 1.0 and math.hypot(*(st.cans_world_xy[k] - a)) > 0.08
        return n

    def _waypoint(self, st, pos, tgt, c, locked):
        """Beside can c, both sides and two distances; a point squeezed by the table limits too close to c is dropped
        (as HomeOverhead._waypoint); the one with the fewest cans on its two legs wins, the far side of c first."""
        p = self.p
        line = tgt - pos
        n = np.array([-line[1], line[0]]) / max(np.hypot(*line), 1e-9)
        side = 1.0 if np.dot(c - pos, n) < 0 else -1.0
        best = None
        for s_ in (side, -side):
            for dm in (p.detour_m, p.detour_m + 0.08):
                w = c + s_ * dm * n
                w = np.array([np.clip(w[0], -p.limit_x, p.limit_x), np.clip(w[1], -p.limit_y, p.limit_y)])
                if math.hypot(*(w - c)) < p.clear_m:
                    continue
                bad = self._blocked(st, pos, w, locked) + self._blocked(st, w, tgt, locked)
                if best is None or bad < best[0]:
                    best = (bad, w)
            if best is not None and best[0] == 0:
                break
        return None if best is None else best[1]

    def _home(self, st: E3aState, locked: list[int]) -> Subgoal:
        p = self.p
        pos = np.asarray(st.pose_xy_yaw[:2])
        face = st.goals_world_xy[1 - self.tg]
        if math.hypot(*pos) <= p.home_tol_m * (2.0 if self.phase == "home_face" else 1.0):
            self.phase = "home_face"
            cam = st.goal_bearing_deg[1 - self.tg]
            e = math.radians(cam) if cam is not None else wrap(
                math.atan2(face[1] - pos[1], face[0] - pos[0]) - st.pose_xy_yaw[2])
            done = abs(math.degrees(e)) <= p.home_tol_deg
            return Subgoal(np.zeros(2), target_yaw_body_rad=e, tol_pos_m=1.0, tol_yaw_rad=math.radians(p.home_tol_deg),
                           hold_stop=done, phase_tag="home_face")
        self.phase = "home"
        pt, tag = self._route(st, (0.0, 0.0), locked)
        return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0 if tag == "direct" else p.wp_tol_m,
                       phase_tag="home" if tag == "direct" else "home_detour")

    def _capture(self, st: E3aState, cs: CaptureState) -> Subgoal:
        """Walk at the target until it rides in the pusher (released: the target only)."""
        others = [k for k in range(4) if k != self.tc]
        c = st.cans_world_xy[self.tc]
        pt, tag = self._route(st, c, others)
        if tag == "direct":
            return Subgoal(to_body(st.pose_xy_yaw, c), tol_pos_m=0.0, maul_freigabe=self.tc, phase_tag="capture")
        return Subgoal(to_body(st.pose_xy_yaw, pt), maul_freigabe=MAUL_NONE, phase_tag="detour")

    def _align(self, st: E3aState, goal_xy) -> Subgoal | None:
        """Walk round to the far side of the can (seen from goal_xy) first, so it is pushed straight at goal_xy."""
        p = self.p
        c, g = st.cans_world_xy[self.tc], np.asarray(goal_xy, float)
        u = (c - g) / max(np.hypot(*(c - g)), 1e-9)
        r = np.asarray(st.pose_xy_yaw[:2]) - c
        ang = math.degrees(math.acos(float(np.clip(np.dot(r, u) / max(np.hypot(*r), 1e-9), -1, 1))))
        if ang <= p.behind_ok_deg + (30.0 if self.phase == "capture" else 0.0):    # hysteresis: no capture/align flip
            return None
        self.phase = "align_behind"
        behind = c + p.behind_m * u
        behind = np.array([np.clip(behind[0], -p.limit_x, p.limit_x), np.clip(behind[1], -p.limit_y, p.limit_y)])
        if math.hypot(*(behind - c)) < 0.12:           # no room behind the can on the table: take it as it comes
            return None
        pt, _ = self._route(st, behind, list(range(4)))
        return Subgoal(to_body(st.pose_xy_yaw, pt), maul_freigabe=MAUL_NONE, phase_tag="align_behind")

    def _captured(self, cs: CaptureState) -> bool:
        return bool(cs.pixel_target_in_pusher)


class SingleCanToGoal(_Base):
    def __init__(self, task: int, params: ExpertParams | None = None, push_to_goal: bool = False):
        super().__init__(task, params)
        self.push_to_goal = push_to_goal

    def step(self, st: E3aState, cs: CaptureState) -> Subgoal:
        look = self._look(st)
        if look is not None:
            return look
        all_cans = list(range(4))
        if self.phase in ("localize", "search", "align_behind", "capture", "detour"):
            if self._captured(cs):
                self.phase = "push_goal" if self.push_to_goal else "release"
                self.release_left = self.p.release_steps
                self.wp = None
            elif not st.can_known[self.tc]:
                self.phase = "search"
                return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
            else:
                if self.push_to_goal:
                    sg = self._align(st, st.goals_world_xy[self.tg])
                    if sg is not None:
                        return sg
                self.phase = "capture"
                return self._capture(st, cs)
        if self.phase == "push_goal":
            g = st.goals_world_xy[self.tg]
            if math.hypot(*(st.cans_world_xy[self.tc] - g)) < self.p.push_tol_m + 0.05 or not self._captured(cs):
                self.phase, self.release_left = "release", self.p.release_steps
            else:
                return Subgoal(to_body(st.pose_xy_yaw, g), tol_pos_m=0.0, maul_freigabe=self.tc,
                               wand_schieben_ok=True, phase_tag="push_goal")
        if self.phase == "release":
            if self.release_left > 0:
                self.release_left -= 1
                return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release")
            self.phase = "home"
        return self._home(st, all_cans)


class PushToPoint(_Base):
    """Expert 2: capture can `can` (default the task's target) and push it to `point` (default the midpoint)."""

    def __init__(self, task: int, params: ExpertParams | None = None, point=(0.0, 0.0), can: int | None = None,
                 tol_m: float = 0.12):
        super().__init__(task, params)
        self.point, self.tol = np.asarray(point, float), tol_m
        if can is not None:
            self.tc = int(can)
        self.done = False

    def step(self, st: E3aState, cs: CaptureState) -> Subgoal:
        if self.done:
            return Subgoal(np.zeros(2), hold_stop=True, phase_tag="done")
        look = self._look(st)
        if look is not None:
            return look
        if self.phase == "release":
            if self.release_left > 0:
                self.release_left -= 1
                return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release")
            self.done = True
            return Subgoal(np.zeros(2), hold_stop=True, phase_tag="done")
        if self._captured(cs):
            self.phase = "push_point"
            if math.hypot(*(st.cans_world_xy[self.tc] - self.point)) <= self.tol:
                self.phase, self.release_left = "release", self.p.release_steps
                return self.step(st, cs)
            return Subgoal(to_body(st.pose_xy_yaw, self.point), tol_pos_m=0.0, maul_freigabe=self.tc,
                           phase_tag="push_point")
        if not st.can_known[self.tc]:
            self.phase = "search"
            return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
        sg = self._align(st, self.point)
        if sg is not None:
            return sg
        self.phase = "capture"
        return self._capture(st, cs)


__all__ = ["ExpertParams", "SingleCanToGoal", "PushToPoint", "LOOK_NONE"]
