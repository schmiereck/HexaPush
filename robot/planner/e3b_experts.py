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

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .contracts import (LOOK_GOAL_A, LOOK_NONE, LOOK_PAN_LEFT, LOOK_PAN_RIGHT, LOOK_SCAN, MAUL_NONE,
                        CaptureState, E3aState, Subgoal, to_body, wrap)


@dataclass
class ExpertParams:
    look_sigma: float = 0.12       # pose sd (m) above which ...
    look_after: int = 10           # ... and this many steps without a goal fix: look at the nearer goal
    look_max: int = 14             # up to ~180 deg of body turn; a look is finished by a goal fix or this limit
    look_cooldown: int = 20        # steps after a look before the next one (no look <-> steer ping-pong)
    clear_m: float = 0.18          # can centre to the walking line (above E1 leg_y1=0.15 + margin so E1/E3b agree)
    detour_m: float = 0.23
    wp_tol_m: float = 0.08         # transit waypoint switch radius (no tight maneuvering around an air point)
    behind_m: float = 0.30         # stand outside E1 sweep_front_m (0.22) + clear_m (0.18) while aligning behind can
    behind_ok_deg: float = 70.0
    align_max_steps: int = 55      # bounded align budget per can (enough to cross table, breaks stuck corner loops)
    release_steps: int = 3
    home_tol_m: float = 0.06
    home_face_tol_mult: float = 1.5  # hysteresis during home_face turns (9 cm instead of 12 cm; live vh2 Runs 2/3)
    home_recenter_max: int = 1       # bounded post-alignment recenter passes if turning/fix left r > home_tol_m
    home_tol_deg: float = 10.0      # sim 40 ep.: 12 -> 8 deg lifts home ok 0.30 -> 0.42 (scatter); live vs2: a turn step
                                    # is ~16 deg, 8 deg pendles -> 10 (above half a live step, architect 2026-12-17)
    look_sigma_home: float = 0.20   # home phase: look only when the pose is this uncertain (live vs2: 80 deg away)
    look_yaw_deg: float = 28.0      # yaw sd (deg) above which look triggers (only genuine yaw loss, not normal drift)
    look_yaw_home_deg: float = 22.0
    face_e3a_yaw_deg: float = 18.0  # in home_face, trust E3a over edge-compressed cam_gb when yaw sd <= this
    look_home_face: bool = True     # allow the look while facing the goal at home: live vs2 it turned the body ~80 deg
                                    # away, but sim_s1_v6 home_b ok 0.25 -> 0.125 without it; kept until the
                                    # realistic sim decides
    push_tol_m: float = 0.10
    pusher_offset_m: float = 0.135  # carried can centre ahead of robot body origin (FRONT 0.085 + PUSHER_DEPTH/2)
    push_lost_max: int = 3          # consecutive unconfirmed frames while pushing before re-acquiring (live flicker)
    push_look: bool = False         # True (v18c + look_head): quick head-only glances while pushing blind (no leg turn)
    push_look_after: int = 12       # blind push steps without any goal fix before triggering a head glance
    push_look_cooldown: int = 18    # steps after a mid-push glance before the next one
    push_look_max: int = 8          # max head steps per 2-side glance (<=3 pan steps per side + home, aborts on fix)
    push_look_reach_deg: float = 70.0  # skip glance beyond this bearing only when E3a is confident (sigma small)
    push_look_blind_max: int = 24   # fallback blind-push cap triggering a recovery sweep even when perpendicular
    limit_x: float = 0.50           # stay inside E0 wall_near interior (table +-0.75 x +-0.40)
    limit_y: float = 0.22
    max_can_age: int = 60          # locked obstacle cans unseen for >60 steps are too stale to block routing (live vo1)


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
        self._path: list[np.ndarray] = []
        self._path_tgt: np.ndarray | None = None
        self._face_blind = 0
        self._face_extra = 0
        self._home_recenter = 0
        self._push_lost = 0
        self._align_steps = 0
        self._push_steps = 0
        self._reback_left = 0
        self._reback_used = 0
        self._wall_push_steps = 0
        self._empty_cap_steps = 0
        self._glance_dir = 1
        self._glance_phase = 0
        self._glance_left = 0
        self._look_last_pan = 0.0
        self._look_parked = 0
        self._head_look_steps = 0
        self._detour_steps = 0
        self._direct_cap_left = 0

    # -- shared pieces ------------------------------------------------------------------------------------------------
    def _look(self, st: E3aState) -> Subgoal | None:
        p = self.p
        if not st.pose_valid:
            return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="localize")
        self.cool = max(0, self.cool - 1)
        if self.phase in ("push_goal", "push_point"):
            self.looking = 0
            self._look_parked = 0
            if not p.push_look:
                return None
            if self._glance_left > 0 and st.steps_since_goal_fix == 0:
                self._glance_left, self._glance_phase, self.cool = 0, 0, p.push_look_cooldown
                return None
            if self._glance_left == 0 and self.cool == 0 and st.steps_since_goal_fix >= p.push_look_after:
                bs = [math.degrees(math.atan2(gb[1], gb[0]))
                      for gb in (to_body(st.pose_xy_yaw, g) for g in st.goals_world_xy)]
                b_near = min(bs, key=abs)
                uncertain_push = (st.sigma_pos > 0.10 or st.sigma_yaw_deg > 18.0
                                  or st.steps_since_goal_fix >= p.push_look_blind_max)
                if abs(b_near) <= p.push_look_reach_deg or uncertain_push:
                    # Start on the expected nearer-goal side, then flip to opposite side if missed (catches yaw drift)
                    if 12.0 <= abs(b_near) <= 85.0:
                        self._glance_dir = 1 if b_near > 0 else -1
                    else:
                        self._glance_dir = -self._glance_dir
                    self._glance_phase = 1
                    self._glance_left = p.push_look_max
            if self._glance_left > 0:
                if self._glance_dir * st.head_pan_deg >= 40.0:
                    if self._glance_phase == 1:
                        self._glance_phase = 2
                        self._glance_dir = -self._glance_dir
                    else:
                        self._glance_left, self._glance_phase, self.cool = 0, 0, p.push_look_cooldown
                        return None
                self._glance_left -= 1
                if self._glance_left == 0:
                    self._glance_phase, self.cool = 0, p.push_look_cooldown
                lt = LOOK_PAN_LEFT if self._glance_dir > 0 else LOOK_PAN_RIGHT
                return Subgoal(np.zeros(2), look_target=lt, maul_freigabe=self.tc, carrying=True, phase_tag="look")
            return None
        self._glance_left = 0
        self._glance_phase = 0
        # while walking at a target in view the body-frame bearing steers, not the world pose: no look there
        # never while facing the goal at home (home_face): the look turns the body ~80 deg away (live vs2)
        no_look = ("capture", "detour", "search", "localize", "push_point", "push_goal") + (() if p.look_home_face else ("home_face",))
        world = (self.phase not in no_look
                 or ((p.look_home_face or self.phase != "home_face") and st.can_age_steps[self.tc] > 0))
        sigma_min = p.look_sigma_home if self.phase.startswith("home") else p.look_sigma
        yaw_min = p.look_yaw_home_deg if self.phase.startswith("home") else p.look_yaw_deg
        uncertain = st.sigma_pos > sigma_min or st.sigma_yaw_deg > yaw_min
        if (world and self.looking == 0 and self.cool == 0 and uncertain
                and st.steps_since_goal_fix >= p.look_after):
            self.looking = p.look_max
            self._look_parked = 0
            self._head_look_steps = 0
        if self.looking and st.steps_since_goal_fix == 0:
            self.looking, self.cool, self._look_parked, self._head_look_steps = 0, p.look_cooldown, 0, 0
        if self.looking:
            if p.push_look and abs(st.head_pan_deg) >= 15.0:
                self._head_look_steps += 1
                if abs(st.head_pan_deg - self._look_last_pan) < 1.0:
                    self._look_parked += 1
                else:
                    self._look_parked = 0
                # Abort normal head-look if parked >=2 steps OR >=5 panned steps without any goal fix (vh6 L2 30<->45 loop)
                if self._look_parked >= 2 or self._head_look_steps >= 5:
                    self.looking, self.cool, self._look_parked, self._head_look_steps = 0, p.look_cooldown, 0, 0
                    return None
            else:
                self._look_parked = 0
            self._look_last_pan = float(st.head_pan_deg)
            self.looking -= 1
            if self.looking == 0:
                self.cool, self._look_parked, self._head_look_steps = p.look_cooldown, 0, 0
            if p.push_look:
                bs = [abs(math.degrees(math.atan2(gb[1], gb[0])))
                      for gb in (to_body(st.pose_xy_yaw, g) for g in st.goals_world_xy)]
                g = int(np.argmin(bs))
            else:
                x, y, _ = st.pose_xy_yaw
                g = int(np.argmin([math.hypot(gx - x, gy - y) for gx, gy in st.goals_world_xy]))
            return Subgoal(np.zeros(2), look_target=LOOK_GOAL_A + g, phase_tag="look")
        return None

    def _obs_known(self, st: E3aState, k: int) -> bool:
        """Locked obstacle can k is known and fresh enough to route around."""
        return bool(st.can_known[k]) and int(st.can_age_steps[k]) <= self.p.max_can_age

    def _route(self, st: E3aState, goal_xy, locked: list[int]):
        """Next point towards goal_xy: direct when the straight line is clear of all locked cans, else a smooth
        lookahead point along a 2D clearance-aware A* path (handles 1 or 2+ blockers and table rails cleanly)."""
        p = self.p
        pos = np.asarray(st.pose_xy_yaw[:2], float)
        tgt = np.asarray(goal_xy, float)
        # External reset (e.g. stack.py sets self.wp = None on E1 escape) also clears the cached A* polyline
        if self.wp is None:
            self._path = []
            self._path_tgt = None

        # Fast path: straight line clear with small hysteresis margin when exiting an active detour
        margin = 0.015 if self._path else 0.0
        if self._blocked(st, pos, tgt, locked, margin=margin) == 0:
            vec = tgt - pos
            dist_tgt = max(math.hypot(*vec), 1e-9)
            u_tgt = vec / dist_tgt
            near_turn = bool(self._path) and any(
                self._obs_known(st, k)
                and math.hypot(*(st.cans_world_xy[k] - pos)) < 0.21
                and float(np.dot(st.cans_world_xy[k] - pos, u_tgt)) > -0.02
                for k in locked
            )
            if not near_turn:
                self.wp, self._path, self._path_tgt = None, [], None
                return tgt, "direct"

        # Prune already-reached prefix of cached path
        while self._path and math.hypot(*(self._path[0] - pos)) < p.wp_tol_m:
            self._path.pop(0)

        # Decide whether to (re)plan with 2D A*
        need_plan = (not self._path or self._path_tgt is None
                     or math.hypot(*(tgt - self._path_tgt)) > 0.06)
        if not need_plan:
            # Check if a newly seen locked can now sits inside the remaining path
            prev = pos
            for pt in self._path:
                if self._blocked(st, prev, pt, locked, margin=-0.015) > 0:
                    need_plan = True
                    break
                prev = pt
        if need_plan:
            self._path = self._plan_astar(st, pos, tgt, locked)
            self._path_tgt = tgt.copy()
            while self._path and math.hypot(*(self._path[0] - pos)) < p.wp_tol_m:
                self._path.pop(0)

        if not self._path:
            self.wp = None
            return tgt, "direct"

        # String-pulling lookahead: aim for the furthest waypoint on the A* path with a clear straight line from pos
        best_idx = 0
        for i, pt in enumerate(self._path):
            if self._blocked(st, pos, pt, locked) == 0:
                best_idx = i
        if best_idx > 0:
            self._path = self._path[best_idx:]
        wp = self._path[0]
        if math.hypot(*(wp - tgt)) < 0.03 and self._blocked(st, pos, tgt, locked) == 0:
            self.wp, self._path = None, []
            return tgt, "direct"
        self.wp = wp
        return wp, "detour"

    def _blocked(self, st, a, b, locked, margin: float = 0.0) -> int:
        n = 0
        clr = self.p.clear_m + margin
        a_a, b_a = np.asarray(a, float), np.asarray(b, float)
        for k in locked:
            if self._obs_known(st, k):
                ck = st.cans_world_xy[k]
                if math.hypot(*(ck - a_a)) <= 0.08:
                    continue
                d, t = _seg_dist(ck, a_a, b_a)
                if d < clr and 0.0 < t < 1.0:
                    # Endpoint-neighbor rule (live vh6 L4: Red & Blue 12 cm apart at +y rail): if locked can k stands
                    # right beside/behind destination b (dist(k, b) < clr), an open-side approach that stays at least
                    # as far from k as dist(k, b) (and >= 9.5 cm) is NOT en-route blocked.
                    d_end = math.hypot(*(ck - b_a))
                    if d_end < clr and d >= max(0.095, d_end - 0.015):
                        continue
                    n += 1
        return n

    def _plan_astar(self, st: E3aState, pos: np.ndarray, tgt: np.ndarray, locked: list[int]) -> list[np.ndarray]:
        """2D clearance-aware A* on a 4 cm grid over the navigable table (~420 cells, <0.4 ms).
        Soft barrier below clear_m lets a robot starting close to a can escape outward while strongly preferring
        >= detour_m clearance around all locked cans (including 2-blocker corridors and rails)."""
        p = self.p
        res = 0.04
        # Grid covers navigable robot-centre box; expand slightly if start/target is near a rail
        xmax = max(p.limit_x, min(0.60, abs(float(pos[0])) + 0.04), min(0.60, abs(float(tgt[0])) + 0.04))
        ymax = max(p.limit_y, min(0.30, abs(float(pos[1])) + 0.04), min(0.30, abs(float(tgt[1])) + 0.04))
        nx = int(round(2.0 * xmax / res)) + 1
        ny = int(round(2.0 * ymax / res)) + 1
        x0, y0 = -xmax, -ymax

        def to_ij(pt):
            i = int(np.clip(round((float(pt[0]) - x0) / res), 0, nx - 1))
            j = int(np.clip(round((float(pt[1]) - y0) / res), 0, ny - 1))
            return i, j

        def to_xy(i, j):
            return np.array([x0 + i * res, y0 + j * res], float)

        obs = [st.cans_world_xy[k] for k in locked if self._obs_known(st, k)]
        # Precompute per-cell soft obstacle + rail cost
        xs = x0 + np.arange(nx) * res
        ys = y0 + np.arange(ny) * res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        cell_pen = np.zeros((nx, ny), float)
        for c in obs:
            d = np.hypot(gx - c[0], gy - c[1])
            # Hard-like wall inside 0.165 m, steep ramp 0.165..0.21 m, gentle margin 0.21..0.25 m
            cell_pen += np.where(d < 0.165, 8.0 + 40.0 * (0.165 - d), 0.0)
            cell_pen += np.where((d >= 0.165) & (d < 0.215), 1.5 * ((0.215 - d) / 0.05) ** 2, 0.0)
            cell_pen += np.where((d >= 0.215) & (d < 0.25), 0.15 * ((0.25 - d) / 0.035) ** 2, 0.0)
        # Rail-avoidance ramp so A* stays clear of E0 wall_near (rails at +-0.40 m, goals at +-0.75 m)
        cell_pen += np.where(np.abs(gy) > 0.20, 0.35 + 6.0 * np.maximum(0.0, np.abs(gy) - 0.22), 0.0)
        cell_pen += np.where(np.abs(gx) > 0.48, 0.35 + 6.0 * np.maximum(0.0, np.abs(gx) - 0.50), 0.0)

        si, sj = to_ij(pos)
        gi, gj = to_ij(tgt)
        if (si, sj) == (gi, gj):
            return [tgt.copy()]

        nbrs = ((-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
                (-1, -1, res * 1.4142), (-1, 1, res * 1.4142), (1, -1, res * 1.4142), (1, 1, res * 1.4142))
        g_cost = {(si, sj): 0.0}
        parent = {}
        pq = [(math.hypot((gi - si) * res, (gj - sj) * res), 0.0, si, sj)]
        visited = set()
        yaw0 = float(st.pose_xy_yaw[2])
        while pq:
            _, gc, ci, cj = heapq.heappop(pq)
            if (ci, cj) in visited:
                continue
            visited.add((ci, cj))
            if (ci, cj) == (gi, gj):
                break
            for di, dj, step_d in nbrs:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < nx and 0 <= nj < ny and (ni, nj) not in visited:
                    # Do not charge obstacle penalty on the exact goal cell itself (e.g. target near a blocker)
                    pen = 0.0 if (ni, nj) == (gi, gj) else float(cell_pen[ni, nj])
                    # Initial turn-time cost (90 deg ~ 5.5 turn steps ~ 0.19 m of walking): prefer the open side we face
                    turn_pen = 0.12 * abs(wrap(math.atan2(dj, di) - yaw0)) if (ci, cj) == (si, sj) else 0.0
                    nc = gc + step_d + pen + turn_pen
                    if nc < g_cost.get((ni, nj), 1e18):
                        g_cost[(ni, nj)] = nc
                        parent[(ni, nj)] = (ci, cj)
                        h = math.hypot((gi - ni) * res, (gj - nj) * res)
                        heapq.heappush(pq, (nc + h, nc, ni, nj))

        if (gi, gj) not in parent:
            return [tgt.copy()]
        raw = []
        cur = (gi, gj)
        while cur != (si, sj):
            raw.append(tgt.copy() if cur == (gi, gj) else to_xy(*cur))
            cur = parent[cur]
        raw.reverse()
        # Keep waypoints spaced ~12 cm apart (plus exact target at the end)
        out: list[np.ndarray] = []
        for pt in raw[:-1]:
            if not out or math.hypot(*(pt - out[-1])) >= 0.10:
                out.append(pt)
        out.append(tgt.copy())
        return out

    def _home(self, st: E3aState, locked: list[int]) -> Subgoal:
        p = self.p
        pos = np.asarray(st.pose_xy_yaw[:2])
        r = math.hypot(*pos)
        face = st.goals_world_xy[1 - self.tg]
        if r <= p.home_tol_m * (p.home_face_tol_mult if self.phase == "home_face" else 1.0):
            self.phase = "home_face"
            cam = st.goal_bearing_deg[1 - self.tg]
            e_e3a = wrap(math.atan2(face[1] - pos[1], face[0] - pos[0]) - st.pose_xy_yaw[2])
            if cam is not None:
                self._face_blind = 0
                # v17t compresses wide goal bearings toward 0 deg when goal B first enters the image edge
                # (~18-26 deg -> 2-8 deg). If cam <= tol while confident E3a still reports > tol, take up to 2 extra
                # turn steps via e_e3a instead of stopping 1 step early (bounded so a biased E3a cannot oscillate).
                if (abs(cam) <= p.home_tol_deg < abs(math.degrees(e_e3a))
                        and st.sigma_yaw_deg <= p.face_e3a_yaw_deg
                        and self._face_extra < 2):
                    self._face_extra += 1
                    e = e_e3a
                else:
                    e = math.radians(cam)
            else:
                e = e_e3a
            done = abs(math.degrees(e)) <= p.home_tol_deg
            # If E3a thinks we are facing goal B but the camera has not seen any goal recently, do a bounded scan
            # to lock onto goal B visually instead of halting with a large unmeasured yaw drift.
            if done and cam is None and st.steps_since_goal_fix >= 3 and self._face_blind < 22:
                self._face_blind += 1
                return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="home_face")
            # Bounded post-alignment recenter (live vh2 Runs 2/3): if turning on the spot / a fresh goal fix left us
            # outside home_tol_m, do at most home_recenter_max short recenter pass(es) (allowing direct BACKWARD when
            # the origin is right behind us) without interrupting mid-turn or looping.
            if done and r > p.home_tol_m and self._home_recenter < p.home_recenter_max:
                self._home_recenter += 1
                self.phase = "home"
                self._face_blind = 0
                self._face_extra = 0
                pt, tag = self._route(st, (0.0, 0.0), locked)
                return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0,
                               reverse_ok=(tag == "direct" and r <= 0.16),
                               phase_tag="home" if tag == "direct" else "home_detour")
            return Subgoal(np.zeros(2), target_yaw_body_rad=e, tol_pos_m=1.0, tol_yaw_rad=math.radians(p.home_tol_deg),
                           hold_stop=done, phase_tag="home_face")
        self.phase = "home"
        self._face_blind = 0
        self._face_extra = 0
        pt, tag = self._route(st, (0.0, 0.0), locked)
        return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0,
                       reverse_ok=(tag == "direct" and r <= 0.16 and self._home_recenter > 0),
                       phase_tag="home" if tag == "direct" else "home_detour")

    def _check_empty_target(self, st: E3aState, cs: CaptureState) -> Subgoal | None:
        """Live B3 / vg3 Run 4 fix: if we stand right on top of the mapped target (<0.18 m) for >=10 steps without
        seeing or capturing it (during capture or align_behind), clear the phantom entry and switch to search."""
        c = st.cans_world_xy[self.tc]
        dist_c = math.hypot(*(c - np.asarray(st.pose_xy_yaw[:2], float)))
        if not self._captured(cs) and dist_c < 0.18 and int(st.can_age_steps[self.tc]) >= 5:
            self._empty_cap_steps += 1
            if self._empty_cap_steps >= 10:
                self._empty_cap_steps = 0
                self.wp, self._path = None, []
                self.phase = "search"
                return Subgoal(np.zeros(2), look_target=LOOK_SCAN, clear_can=self.tc, phase_tag="search")
        else:
            self._empty_cap_steps = 0
        return None

    def _capture(self, st: E3aState, cs: CaptureState) -> Subgoal:
        """Walk at the target until it rides in the pusher (released: the target only)."""
        others = [k for k in range(4) if k != self.tc]
        c = st.cans_world_xy[self.tc]
        if self._direct_cap_left > 0:
            self._direct_cap_left -= 1
            return Subgoal(to_body(st.pose_xy_yaw, c), tol_pos_m=0.0, maul_freigabe=self.tc, phase_tag="capture")
        pt, tag = self._route(st, c, others)
        if tag == "direct":
            self._detour_steps = 0
            return Subgoal(to_body(st.pose_xy_yaw, c), tol_pos_m=0.0, maul_freigabe=self.tc, phase_tag="capture")
        self._detour_steps += 1
        pos = np.asarray(st.pose_xy_yaw[:2], float)
        crowded = any(self._obs_known(st, k) and math.hypot(*(st.cans_world_xy[k] - c)) < self.p.clear_m + 0.04
                      for k in others)
        if crowded and self._detour_steps >= 16 and math.hypot(*(c - pos)) <= 0.45:
            # Bounded detour escape for tight-pair cans (live vh6 L4): commit to direct capture for 16 steps
            self._detour_steps = 0
            self._direct_cap_left = 15
            self.wp, self._path = None, []
            return Subgoal(to_body(st.pose_xy_yaw, c), tol_pos_m=0.0, maul_freigabe=self.tc, phase_tag="capture")
        return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=MAUL_NONE, phase_tag="detour")

    def _align(self, st: E3aState, goal_xy) -> Subgoal | None:
        """Walk round to the far side of the can (seen from goal_xy) first, so it is pushed straight at goal_xy.
        When straight behind is blocked by a wall or another can, try angled side-approach points (+-45 / +-70 deg)
        that stay inside the table, clear of all cans, and do not drive the can into a non-target side rail."""
        p = self.p
        if self._align_steps >= p.align_max_steps:
            return None
        c, g = st.cans_world_xy[self.tc], np.asarray(goal_xy, float)
        u = (c - g) / max(np.hypot(*(c - g)), 1e-9)
        pos = np.asarray(st.pose_xy_yaw[:2], float)
        r = pos - c
        ang = math.degrees(math.acos(float(np.clip(np.dot(r, u) / max(np.hypot(*r), 1e-9), -1, 1))))
        if ang <= p.behind_ok_deg + (30.0 if self.phase == "capture" else 0.0):    # hysteresis: no capture/align flip
            return None

        # Candidate approach angles around `u`: prefer straight behind (0 deg), then nearer side (+-45, +-70 deg).
        cross = u[0] * r[1] - u[1] * r[0]
        sgn = 1.0 if cross >= 0.0 else -1.0
        behind = None
        fallback = None
        for deg in (0.0, sgn * 45.0, -sgn * 45.0, sgn * 70.0, -sgn * 70.0):
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            du = np.array([ca * u[0] - sa * u[1], sa * u[0] + ca * u[1]], float)
            cand = c + p.behind_m * du
            cand = np.array([np.clip(cand[0], -p.limit_x, p.limit_x), np.clip(cand[1], -p.limit_y, p.limit_y)])
            v = cand - c
            dist_c = math.hypot(*v)
            if dist_c < p.clear_m + 0.02:
                continue
            cand_ang = math.degrees(math.acos(float(np.clip(np.dot(v, u) / max(dist_c, 1e-9), -1.0, 1.0))))
            if cand_ang > 90.0:
                continue
            blocked = any(
                k != self.tc and self._obs_known(st, k) and math.hypot(*(cand - st.cans_world_xy[k])) < p.clear_m
                for k in range(4)
            )
            if blocked:
                continue
            if fallback is None:
                fallback = cand
            # Avoid approaching from the table interior straight towards a non-target side rail (live vg2/vg3)
            push_u = -v / max(dist_c, 1e-9)
            proj_y = float(c[1] + 0.18 * push_u[1])
            into_side_rail = (
                (proj_y > 0.34 and g[1] < 0.18) or (proj_y < -0.34 and g[1] > -0.18)
            )
            if not into_side_rail:
                behind = cand
                break
        if behind is None:
            behind = fallback
        if behind is None:
            return None
        # Exit align_behind once we actually reach the chosen staging point (fixes 55-step stalls when cand_ang > 70 deg)
        if math.hypot(*(pos - behind)) <= p.wp_tol_m:
            return None
        self.phase = "align_behind"
        self._align_steps += 1
        pt, _ = self._route(st, behind, list(range(4)))
        return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=MAUL_NONE, phase_tag="align_behind")

    def _captured(self, cs: CaptureState) -> bool:
        return bool(cs.pixel_target_in_pusher)

    def _carried_xy(self, st: E3aState) -> np.ndarray:
        """World-frame position of a can currently carried in the pusher (works for both PoseFilter and E3aH2)."""
        x, y, th = st.pose_xy_yaw
        d = self.p.pusher_offset_m
        return np.array([x + d * math.cos(th), y + d * math.sin(th)], float)

    def _push_needs_reback(self, st: E3aState, dst) -> bool:
        """Back off briefly (bounded at most twice per can) only if pushing presses squarely into a non-target side rail
        (|sin(th)| > 0.65, |ty| > 0.38 m for 3 steps; live vg3 Run 3 was yaw=-94 deg, ty=-0.43 m) or opposite end wall,
        or stalls >45 steps."""
        if self._reback_used >= 2:
            return False
        x, y, th = st.pose_xy_yaw
        dst_a = np.asarray(dst, float)
        tx, ty = x + 0.18 * math.cos(th), y + 0.18 * math.sin(th)
        dist_dst = math.hypot(tx - dst_a[0], ty - dst_a[1])
        hit_side = (
            (ty > 0.38 and math.sin(th) > 0.65 and (dst_a[1] < 0.18 or dist_dst > 0.25))
            or (ty < -0.38 and math.sin(th) < -0.65 and (dst_a[1] > -0.18 or dist_dst > 0.25))
        )
        hit_wrong_end = (
            (tx > 0.68 and math.cos(th) > 0.65 and dst_a[0] < 0.1)
            or (tx < -0.68 and math.cos(th) < -0.65 and dst_a[0] > -0.1)
        )
        self._wall_push_steps = self._wall_push_steps + 1 if (hit_side or hit_wrong_end) else 0
        return self._wall_push_steps >= 3 or self._push_steps >= 45

    def _step_reback(self) -> Subgoal | None:
        if self._reback_left > 0:
            self._reback_left -= 1
            return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="reback")
        return None


class SingleCanToGoal(_Base):
    def __init__(self, task: int, params: ExpertParams | None = None, push_to_goal: bool = False):
        super().__init__(task, params)
        self.push_to_goal = push_to_goal

    def step(self, st: E3aState, cs: CaptureState) -> Subgoal:
        look = self._look(st)
        if look is not None:
            return look
        rb = self._step_reback()
        if rb is not None:
            return rb
        all_cans = list(range(4))
        if self.phase in ("localize", "search", "align_behind", "capture", "detour"):
            if self._captured(cs):
                self.phase = "push_goal" if self.push_to_goal else "release"
                self.release_left = self.p.release_steps
                self._push_lost = 0
                self._push_steps = 0
                self.wp = None
            elif not st.can_known[self.tc]:
                self.phase = "search"
                return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
            else:
                sg_emp = self._check_empty_target(st, cs)
                if sg_emp is not None:
                    return sg_emp
                if self.push_to_goal:
                    sg = self._align(st, st.goals_world_xy[self.tg])
                    if sg is not None:
                        return sg
                self.phase = "capture"
                return self._capture(st, cs)
        if self.phase == "push_goal":
            g = st.goals_world_xy[self.tg]
            if abs(st.head_pan_deg) > 1.0:
                # Head is returning home from a mid-push glance (real pusher pixel/cip bits are blind under pan):
                # keep pushing phase intact so E2 emits LOOK_HOME before resuming locomotion.
                others = [k for k in range(4) if k != self.tc]
                pt, _ = self._route(st, g, others)
                return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=self.tc,
                               wand_schieben_ok=True, carrying=True, phase_tag="push_goal")
            if self._captured(cs):
                self._push_lost = 0
            else:
                self._push_lost += 1
            carried = self._carried_xy(st)
            gdist = math.hypot(*(carried - g))
            sx_goal = -1.0 if self.tg == 0 else 1.0
            facing_goal = sx_goal * math.cos(float(st.pose_xy_yaw[2])) > 0.6
            at_goal_wall = (
                (gdist < 0.16 and abs(carried[1]) < 0.14 and self._push_steps >= 28)
                or (facing_goal and gdist < 0.26 and abs(carried[1]) < 0.16 and self._push_steps >= 26)
            )
            if self._captured(cs) and (gdist < self.p.push_tol_m or at_goal_wall):
                self.phase, self.release_left, self._push_lost, self._push_steps, self._wall_push_steps = (
                    "release", self.p.release_steps, 0, 0, 0)
            elif self._push_lost >= self.p.push_lost_max:
                self.phase, self._push_lost, self._push_steps, self._wall_push_steps, self.wp = "capture", 0, 0, 0, None
                if not st.can_known[self.tc]:
                    self.phase = "search"
                    return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
                return self._capture(st, cs)
            elif self._push_needs_reback(st, g):
                self._reback_left = self.p.release_steps
                self._reback_used += 1
                self._push_steps, self._push_lost, self._align_steps, self._wall_push_steps, self.wp = 0, 0, 0, 0, None
                self.phase = "localize"
                return self._step_reback()
            else:
                self._push_steps += 1
                others = [k for k in range(4) if k != self.tc]
                pt, _ = self._route(st, g, others)
                return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=self.tc,
                               wand_schieben_ok=True, carrying=True, phase_tag="push_goal")
        if self.phase == "release":
            if self.release_left > 0:
                self.release_left -= 1
                return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release")
            self.phase = "home"
        return self._home(st, all_cans)


class PushToPoint(_Base):
    """Expert 2: capture can `can` (default the task's target) and push it to `point` (default the midpoint)."""

    def __init__(self, task: int, params: ExpertParams | None = None, point=(0.0, 0.0), can: int | None = None,
                 tol_m: float = 0.10):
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
        rb = self._step_reback()
        if rb is not None:
            return rb
        if self.phase == "release":
            if self.release_left > 0:
                self.release_left -= 1
                return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release")
            self.done = True
            return Subgoal(np.zeros(2), hold_stop=True, phase_tag="done")
        if self.phase == "push_point" and abs(st.head_pan_deg) > 1.0:
            others = [k for k in range(4) if k != self.tc]
            pt, _ = self._route(st, self.point, others)
            return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=self.tc,
                           carrying=True, phase_tag="push_point")
        pushing = self._captured(cs) or (self.phase == "push_point" and self._push_lost + 1 < self.p.push_lost_max)
        if pushing:
            self._push_lost = 0 if self._captured(cs) else self._push_lost + 1
            self.phase = "push_point"
            if self._captured(cs) and math.hypot(*(self._carried_xy(st) - self.point)) <= self.tol:
                self.phase, self.release_left, self._push_lost, self._push_steps = "release", self.p.release_steps, 0, 0
                return self.step(st, cs)
            if self._push_needs_reback(st, self.point):
                self._reback_left = self.p.release_steps
                self._reback_used += 1
                self._push_steps, self._push_lost, self._align_steps, self._wall_push_steps, self.wp = 0, 0, 0, 0, None
                self.phase = "localize"
                return self._step_reback()
            self._push_steps += 1
            others = [k for k in range(4) if k != self.tc]
            pt, _ = self._route(st, self.point, others)
            return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=self.tc,
                           carrying=True, phase_tag="push_point")
        self._push_lost = 0
        self._push_steps = 0
        if not st.can_known[self.tc]:
            self.phase = "search"
            return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
        sg_emp = self._check_empty_target(st, cs)
        if sg_emp is not None:
            return sg_emp
        sg = self._align(st, self.point)
        if sg is not None:
            return sg
        self.phase = "capture"
        return self._capture(st, cs)


class MultiCanToTargets(_Base):
    """Expert 3 (wiki/19 §3): sequentially deliver multiple cans to per-can target points on the table using the exact
    same unchanged E3a/E2/E1/E0 stack. Callers populate CaptureState.pixel_target_in_pusher for `expert.tc`."""

    def __init__(self, targets: dict[int, tuple[float, float]], params: ExpertParams | None = None,
                 tol_m: float = 0.10, order: list[int] | None = None, wand_schieben_ok: bool = False):
        first = int(order[0]) if order else int(next(iter(targets)))
        super().__init__(task=first * 2, params=params)
        self.targets = {int(k): np.asarray(v, float) for k, v in targets.items()}
        self.order = [int(k) for k in order] if order is not None else None
        self.tol = float(tol_m)
        self.wand_schieben_ok = bool(wand_schieben_ok)
        self.finished: set[int] = set()
        self.active_can: int | None = None
        self.done = False

    def _pick_can(self, st: E3aState, cs: CaptureState) -> int | None:
        pos = np.asarray(st.pose_xy_yaw[:2], float)
        # Only auto-mark a never-touched can as already at its destination on a close, current sighting (avoid E3a FP)
        for k, dst in self.targets.items():
            if k not in self.finished and st.can_known[k] and int(st.can_age_steps[k]) == 0:
                if k == self.active_can and (self._captured(cs) or self.phase == "push_point"):
                    continue
                if (math.hypot(*(st.cans_world_xy[k] - pos)) <= 0.35
                        and math.hypot(*(st.cans_world_xy[k] - dst)) <= self.tol * 0.5):
                    self.finished.add(k)
        remaining = [k for k in (self.order or list(self.targets)) if k not in self.finished]
        if not remaining:
            self.done = True
            return None
        if self.active_can in remaining and (st.can_known[self.active_can] or self.phase == "push_point"):
            return self.active_can
        known = [k for k in remaining if st.can_known[k]]
        if not known:
            return None
        chosen = known[0] if self.order is not None else min(
            known, key=lambda k: math.hypot(*(st.cans_world_xy[k] - pos)))
        self.active_can = chosen
        self.tc = chosen
        self.wp, self._path, self._align_steps, self._push_steps, self._reback_used, self._wall_push_steps = (
            None, [], 0, 0, 0, 0)
        return chosen

    def step(self, st: E3aState, cs: CaptureState) -> Subgoal:
        if self.done:
            return Subgoal(np.zeros(2), hold_stop=True, phase_tag="done")
        look = self._look(st)
        if look is not None:
            return look
        rb = self._step_reback()
        if rb is not None:
            return rb
        if self.phase == "release":
            if self.release_left > 0:
                self.release_left -= 1
                return Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release")
            if self.active_can is not None:
                self.finished.add(self.active_can)
                self.active_can = None
            self.wp, self._path, self._push_lost, self._align_steps, self._push_steps, self._reback_used, self._wall_push_steps = (
                None, [], 0, 0, 0, 0, 0)
            self.phase = "select"
        k = self._pick_can(st, cs)
        if self.done:
            return Subgoal(np.zeros(2), hold_stop=True, phase_tag="done")
        if k is None:
            self.phase = "search"
            return Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search")
        dst = self.targets[k]
        if self.phase == "push_point" and abs(st.head_pan_deg) > 1.0:
            others = [j for j in range(4) if j != k]
            pt, _ = self._route(st, dst, others)
            return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=k,
                           wand_schieben_ok=self.wand_schieben_ok, carrying=True, phase_tag="push_point")
        pushing = self._captured(cs) or (self.phase == "push_point" and self._push_lost + 1 < self.p.push_lost_max)
        if pushing:
            self._push_lost = 0 if self._captured(cs) else self._push_lost + 1
            self.phase = "push_point"
            if self._captured(cs) and math.hypot(*(self._carried_xy(st) - dst)) <= self.tol:
                self.phase, self.release_left, self._push_lost, self._push_steps = "release", self.p.release_steps, 0, 0
                self.wp, self._path = None, []
                return self.step(st, cs)
            if self._push_needs_reback(st, dst):
                self._reback_left = self.p.release_steps
                self._reback_used += 1
                self._push_steps, self._push_lost, self._align_steps, self._wall_push_steps, self.wp = 0, 0, 0, 0, None
                self.phase = "select"
                return self._step_reback()
            self._push_steps += 1
            others = [j for j in range(4) if j != k]
            pt, _ = self._route(st, dst, others)
            return Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, maul_freigabe=k,
                           wand_schieben_ok=self.wand_schieben_ok, carrying=True, phase_tag="push_point")
        self._push_lost = 0
        self._push_steps = 0
        sg_emp = self._check_empty_target(st, cs)
        if sg_emp is not None:
            return sg_emp
        sg = self._align(st, dst)
        if sg is not None:
            return sg
        self.phase = "capture"
        return self._capture(st, cs)


class CollectAllToCenter(MultiCanToTargets):
    """Preset multi-can expert: gather the selected cans into non-overlapping slots around the table midpoint."""

    SLOTS = ((0.09, 0.09), (-0.09, 0.09), (0.09, -0.09), (-0.09, -0.09))

    def __init__(self, cans=(0, 1, 2, 3), params: ExpertParams | None = None, tol_m: float = 0.10):
        targets = {int(c): self.SLOTS[i % len(self.SLOTS)] for i, c in enumerate(cans)}
        super().__init__(targets, params=params, tol_m=tol_m)


class PushAllToCorners(MultiCanToTargets):
    """Preset multi-can expert: push the selected cans into the four rail-safe table corners."""

    CORNERS = ((-0.46, 0.22), (0.46, 0.22), (-0.46, -0.22), (0.46, -0.22))

    def __init__(self, cans=(0, 1, 2, 3), params: ExpertParams | None = None, tol_m: float = 0.12):
        targets = {int(c): self.CORNERS[i % len(self.CORNERS)] for i, c in enumerate(cans)}
        super().__init__(targets, params=params, tol_m=tol_m, wand_schieben_ok=True)


EXPERT_NAMES = ("capture_home", "push_goal", "push_center", "collect_center", "push_corners")


def make_expert(name: str, task: int = 0, cans: tuple[int, ...] = (0, 1, 2, 3),
                params: ExpertParams | None = None):
    """Factory for exchangeable E3b experts sharing the exact same E3a/E2/E1/E0 stack."""
    if name == "capture_home":
        return SingleCanToGoal(task, params=params, push_to_goal=False)
    if name == "push_goal":
        return SingleCanToGoal(task, params=params, push_to_goal=True)
    if name == "push_center":
        return PushToPoint(task, params=params, point=(0.0, 0.0))
    if name == "collect_center":
        return CollectAllToCenter(cans=cans, params=params)
    if name == "push_corners":
        return PushAllToCorners(cans=cans, params=params)
    raise ValueError(f"unknown expert {name!r}; expected one of {EXPERT_NAMES}")


__all__ = ["ExpertParams", "SingleCanToGoal", "PushToPoint", "MultiCanToTargets", "CollectAllToCenter",
           "PushAllToCorners", "EXPERT_NAMES", "make_expert", "LOOK_NONE"]
