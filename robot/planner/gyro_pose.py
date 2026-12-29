"""Where is the robot: turn from its gyro, way from the executed action, corrected by the goal boards it sees.

A plain filter (EKF over x, y, yaw), no net. The point is the turn: without a goal in the picture every other estimate has
to believe the commanded turn, which is wrong as soon as the robot slips or is stuck (ProveNet wiki/20: after 154 steps the
commanded turn was off by 215 deg, the gyro by 2 deg). The angle summed up on the robot (Adeept_RaspClaws FT55) does not drift
noticeably, so its error is small and does not grow with every step.

The can map is the one of RemotePose. Without a gyro value the commanded turn is used, with matching uncertainty."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot.target_memory import MOTION_TRAIN

from .contracts import wrap
from .e3a_remote import RemotePose
from .orient import GOALS

WALK = frozenset(range(1, 9))
TURN_LEFT, TURN_RIGHT = 3, 4
RAIL_X, RAIL_Y = 0.75, 0.40        # inner edges


@dataclass
class GyroPoseParams:
    start_m: float = 0.06           # uncertainty of the start pose
    start_deg: float = 8.0
    way: float = 0.9                # real way / commanded way
    way_sd: float = 0.015           # per walking step, m
    rest_sd: float = 0.002          # per other step, m
    turn_sd_deg: float = 0.5        # per step with a gyro (drift in vd6_1: 17 deg in 600 steps)
    blind_turn_sd_deg: float = 7.0  # per walking step without one
    # Goal board seen by the encoder. Its bearing is poor: a board at the edge of the picture or close by is reported 20 to
    # 30 deg too far in the middle (vd6_1), so the gyro is trusted more.
    bearing_sd_deg: float = 18.0
    # With the separate bearing head of NetResearch (b1, `bearing()`): 4 instead of 14 deg off with a can in the pusher, but it
    # reports its own error too small, so a fixed value (stored live runs: 6 to 18 make little difference).
    head_bearing_sd_deg: float = 9.0
    range_sd_m: float = 0.05        # + range_rel * distance
    range_rel: float = 0.12
    goal_pan_max_deg: float = 7.5   # goals seen with the head turned further do not count
    # A goal moves the pose only when the encoder is this sure of it, cans count from vis_min (0.5) on. 288 new scenes in the simulator:
    # own position 4.9 -> 4.4 cm, better in 169 and worse in 100; solved 150 -> 163 may be chance (ProveNet wiki/20 13.15).
    goal_vis_min: float = 0.9
    # The rails: the robot's centre never gets further out than this (99 % of ~11000 steps under the overhead camera), and
    # pushing towards a rail from close by it makes only part of the way.
    reach_x: float = 0.64
    reach_y: float = 0.28
    rail_band: float = 0.05
    rail_way: float = 0.5
    # rail_pose: turning in front of a rail the legs push the robot back: 3.3 mm per step over 1080 stretches in 88 live runs, 1 mm in
    # the open. In vd12_1 that made 28 cm in 130 steps, unnoticed.
    turn_back_m: float = 0.0033
    turn_back_gap_m: float = 0.26   # rail this close to the robot's centre, on the side it faces
    gate: float = 12.0              # chi2: a sighting further off is not this goal ...
    # ... but so many in a row mean the pose is wrong: widen it. With 5 it gave in to boards that were not in the picture
    # at all (vd7_3, stuck in a corner: 32 of 61 sightings of goal B were impossible, pose off by up to 1.1 m).
    doubt: int = 8
    # The heading gets little of that doubt: over 850 steps with 8.5 turns the gyro stayed within about 6 deg, while 30 deg here
    # let false goal sightings turn the pose by 74 and 110 deg (vd9_5). Not less: a really wrong heading (115 deg) still has to
    # be found again from both goals (17 frames instead of 8).
    doubt_deg: float = 15.0
    # rail_pose: a can cannot stand further out than this (rail minus can radius). Seen further out, it is the pose that is off,
    # by about that much (24 live runs: 6 to 10 cm too far -> pose 11 cm off, 10 to 20 -> 14). Only what exceeds the margin
    # is taken back: without it the pose leaves real rails, seen distances are up to 6 cm too long.
    can_x: float = 0.7125
    can_y: float = 0.3625
    can_margin_m: float = 0.05


class GyroPose(RemotePose):
    def __init__(self, pan_max: float = 7.5, yaw0: float = 0.0, params: GyroPoseParams | None = None,
                 rail_pose: bool = False, **kw):
        super().__init__(pan_max=pan_max, **kw)
        self.p = p = params or GyroPoseParams()
        self.pose = np.array([0.0, 0.0, wrap(float(yaw0))])
        self.cov = np.diag([p.start_m ** 2, p.start_m ** 2, math.radians(p.start_deg) ** 2])
        self.pose_valid = True
        self._todo = (0, 0.0)               # executed action not yet in the pose
        self._angle: float | None = None    # last gyro angle, deg
        self._next: float | None = None     # the one of the coming frame
        self._turn_sd: float | None = None  # how far to trust it, deg; None = as a gyro
        self._doubt = 0
        self._bearing = None                # goals A, B of the coming frame from the separate bearing head, deg
        self._can_bearing = None            # the same for the four cans
        self.goal_factor = 1.0              # on the goal bearing of that head, set by CommandStack for every frame
        self.blind = 0                      # frames without a gyro value
        self.rail_pose = bool(rail_pose)     # the two rules for the pose at the rails (GyroPoseParams)
        self.rail_fixes = 0                 # sightings that moved the pose

    def gyro(self, angle_deg: float | None, sd_deg: float | None = None) -> None:
        """Angle turned so far (deg, left positive, not wrapped) at the time of the coming frame; None = no value.
        sd_deg: uncertainty of the turn since the last frame, for an angle that does not come from a gyro (turn from the pictures)."""
        self._next = None if angle_deg is None or not math.isfinite(angle_deg) else float(angle_deg)
        self._turn_sd = None if sd_deg is None else float(sd_deg)

    @property
    def angle(self) -> float | None:
        """Gyro angle of the last frame (deg, left positive, not wrapped), None without a gyro."""
        return self._angle

    def bearing(self, goals_deg, cans_deg=None) -> None:
        """Bearings of goals A and B (deg from the robot centre, left positive) in the coming frame from the separate bearing
        head; None = take those of the position head. Whether a goal is seen at all still comes from vis. cans_deg: the same
        for the four cans on the map. Close by (14 to 27 cm) b1 is 4 to 5 deg off, the position head 11 deg (yellow 17) and
        mostly to the left: the net then turns past the can again and again (vd10, vd11)."""
        self._bearing = None if goals_deg is None else [float(v) for v in goals_deg]
        self._can_bearing = None if cans_deg is None else [math.radians(float(v)) for v in cans_deg]

    def _turned_cans(self, pos):
        """pos with the cans in the direction of the bearing head; distances stay."""
        if self._can_bearing is None or pos is None:
            return pos
        pos = np.array(pos, float)
        for k, b in enumerate(self._can_bearing):
            if math.isfinite(b):
                pos[k, :2] = math.hypot(pos[k, 0], pos[k, 1]) * np.array([math.cos(b), math.sin(b)])
        return pos

    def standing(self, angle_deg: float | None) -> None:
        """The pose just given was measured now, not at the last frame: forget what the legs turned since then."""
        self._todo = (0, 0.0)
        self._angle = None if angle_deg is None or not math.isfinite(angle_deg) else float(angle_deg)

    def move(self, action: int, cycles: float = 1.0) -> None:
        self._todo = (int(action), float(cycles))

    def reanchor(self, pose, sigma, cans) -> None:
        super().reanchor(pose, sigma, cans)
        self.pending = None                 # nobody else to tell
        self._doubt = 0

    def _predict(self) -> None:
        p, (a, cyc) = self.p, self._todo
        self._todo = (0, 0.0)
        walks = a in WALK and cyc > 0
        dx, dy, dyaw = (float(v) * cyc for v in MOTION_TRAIN.get(a, (0.0, 0.0, 0.0)))
        if self._next is not None and self._angle is not None:
            turn, sd = math.radians(self._next - self._angle), math.radians(p.turn_sd_deg if self._turn_sd is None else self._turn_sd)
        else:
            turn, sd = math.radians(dyaw), math.radians(p.blind_turn_sd_deg if walks else 0.5)
            self.blind += 1
        # a frame without a value keeps no old angle: the turn of that frame was already taken from the command
        self._angle, self._next = self._next, None
        th = self.pose[2] + turn / 2
        c, s = math.cos(th), math.sin(th)
        dx, dy = dx * p.way, dy * p.way
        if self.rail_pose and a in (TURN_LEFT, TURN_RIGHT) and walks and self._faces_rail(c, s):
            dx -= p.turn_back_m * cyc
        F = np.eye(3)
        F[0, 2], F[1, 2] = -s * dx - c * dy, c * dx - s * dy
        way = p.way_sd if walks else p.rest_sd
        go = np.array([c * dx - s * dy, s * dx + c * dy])
        reach = np.array([p.reach_x, p.reach_y])
        if np.any((np.abs(self.pose[:2]) > reach - p.rail_band) & (go * self.pose[:2] > 0)):
            go *= p.rail_way
        self.pose = np.array([*np.clip(self.pose[:2] + go, -reach, reach), wrap(self.pose[2] + turn)])
        self.cov = F @ self.cov @ F.T + np.diag([way ** 2, way ** 2, sd ** 2])

    def _faces_rail(self, c: float, s: float) -> bool:
        x, y = self.pose[:2]
        near = self.p.turn_back_gap_m
        return (RAIL_X - abs(x) < near and c * math.copysign(1.0, x) > 0.5) or (RAIL_Y - abs(y) < near and s * math.copysign(1.0, y) > 0.5)

    def _goal(self, g: int, seen) -> bool:
        """One goal sighting (robot frame). False if it does not fit the pose."""
        p, (ex, ey) = self.p, (GOALS[g][0] - self.pose[0], GOALS[g][1] - self.pose[1])
        r2, d = ex * ex + ey * ey, math.hypot(float(seen[0]), float(seen[1]))
        r = math.sqrt(r2)
        if r < 0.12 or d < 0.05:
            return True
        b, sd = math.atan2(seen[1], seen[0]), p.bearing_sd_deg
        if self._bearing is not None and math.isfinite(self._bearing[g]):
            b, sd = math.radians(self._bearing[g] * self.goal_factor), p.head_bearing_sd_deg
        z = np.array([wrap(b - wrap(math.atan2(ey, ex) - self.pose[2])), d - r])
        H = np.array([[ey / r2, -ex / r2, -1.0], [-ex / r, -ey / r, 0.0]])
        R = np.diag([math.radians(sd) ** 2, (p.range_sd_m + p.range_rel * d) ** 2])
        Si = np.linalg.inv(H @ self.cov @ H.T + R)
        if z @ Si @ z > p.gate:
            return False
        K = self.cov @ H.T @ Si
        self.pose = self.pose + K @ z
        self.pose = np.array([np.clip(self.pose[0], -p.reach_x, p.reach_x), np.clip(self.pose[1], -p.reach_y, p.reach_y),
                              wrap(self.pose[2])])
        self.cov = (np.eye(3) - K @ H) @ self.cov
        self.cov = (self.cov + self.cov.T) / 2
        return True

    def _can_beyond_rail(self, seen) -> None:
        """A can (robot frame) that would stand on or behind the rail: move the pose back. Turning in front of a rail makes the
        robot slide away from it unnoticed, without a goal in view (vd12_1: 28 cm in 130 steps)."""
        p, d = self.p, math.hypot(float(seen[0]), float(seen[1]))
        if not 0.10 < d < 1.35:
            return
        for i, limit in enumerate((p.can_x, p.can_y)):
            a = self.pose[2] + math.atan2(seen[1], seen[0])
            u = (math.cos(a), math.sin(a))
            at = self.pose[i] + d * u[i]
            over = abs(at) - limit - p.can_margin_m
            if over <= 0.0:
                continue
            H = np.array([float(i == 0), float(i == 1), 0.0])           # the heading is left to the gyro
            var = ((p.range_sd_m + p.range_rel * d) * u[i]) ** 2 + (math.radians(p.head_bearing_sd_deg) * d * u[1 - i]) ** 2
            s = float(H @ self.cov @ H) + var
            if over * over / s > p.gate:
                continue
            K = self.cov @ H / s
            self.pose = self.pose - K * math.copysign(over, at)
            self.pose = np.array([np.clip(self.pose[0], -p.reach_x, p.reach_x), np.clip(self.pose[1], -p.reach_y, p.reach_y),
                                  wrap(self.pose[2])])
            self.cov = self.cov - np.outer(K, H @ self.cov)
            self.cov = (self.cov + self.cov.T) / 2
            self.rail_fixes += 1

    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        self._predict()
        if vis is not None and pos is not None and abs(float(pan)) < self.p.goal_pan_max_deg:
            fits = [self._goal(g, pos[4 + g]) for g in (0, 1) if vis[4 + g] > self.p.goal_vis_min]
            if fits:
                self._doubt = 0 if any(fits) else self._doubt + 1
                if self._doubt >= self.p.doubt:
                    self.cov = self.cov + np.diag([0.15 ** 2, 0.15 ** 2, math.radians(self.p.doubt_deg) ** 2])
                    self._doubt = 0
        pos = self._turned_cans(pos)
        if self.rail_pose and vis is not None and pos is not None and abs(float(pan)) < self.p.goal_pan_max_deg:
            for k in range(4):
                if vis[k] > self.vis_min and k != self._carried_k:
                    self._can_beyond_rail(pos[k])
        super().observe(pos, vis, pan, tilt)
        self._bearing = self._can_bearing = None


__all__ = ["GyroPose", "GyroPoseParams"]
