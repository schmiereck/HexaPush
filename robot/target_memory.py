"""E3a-lite: hand-built egocentric object memory between the NetResearch encoder and the FSM (user 2026-12-10, Weg A).

Wiki note 19 (ProveNet) plans a learned spatial memory E3a ("where are the things?") above the per-frame encoder.
This is a small hand-built stand-in for that level, task independent, so the per-frame level stays as it is:

    encoder percept per frame: pos [6,2] robot frame (cans 0..3, goals 4..5), vis [6] probabilities
    -> ObjectMemory.step(pos, vis, pan, tilt, executed action, gait cycles)
    -> remembered pos [6,2] + confidence (log-odds) -> code_v0 built locally, same 12 bits as the encoder's code

Per object the memory keeps a position in the robot frame and a log-odds confidence that the object is there:
    predict  the executed action moves the robot (MOTION_LIVE x gait cycles, measured with the overhead camera), so every
             remembered position is shifted and rotated the other way
    seen     (vis > 0.5) near the remembered position: position blends towards the measurement, confidence rises;
             far from a confident memory: the memory loses confidence, a new place is taken only once it is weak
    unseen   while the remembered position lies in the camera's field of view: confidence drops a little;
             outside the field of view (behind, beside, under the pusher) it only fades slowly (decay)
    output   a sighting that fits the memory is reported at once (as without memory); an unseen object is reported
             ('held') once its confidence passed `on` until it falls to `off`, and only while it lies within
             hold_max_deg of straight ahead
    match    by distance or, since the encoder's range is poor far away, by bearing (gate_deg)
A held can that is not seen gives way to another can seen on (nearly) the same spot (clash_m, live d14).
Dropouts of a confirmed object therefore no longer flip bit 0; v1 (d06, 2026-12-11) also delayed the first report
until a second sighting and lost far targets a turning robot sees for one frame only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Ego-motion per executed action and 1 s gait cycle: (forward m, left m, yaw deg), medians from the overhead camera over
# all live_fsm runs 2026-12-08..10 (~13000 steps, `amount_cycles == 1`). sim MOTION_V5 differs mainly for the arcs
# (live ~ +3.7 / -5.4 deg instead of +-10 deg) and the turns (live 14.9 instead of 13 deg).
MOTION_LIVE = {
    0: (0.0, 0.0, 0.0), 1: (0.030, 0.0, -1.3), 2: (-0.029, 0.0, 1.0), 3: (0.0, 0.0, 14.9), 4: (0.0, 0.0, -14.9),
    5: (0.022, 0.0, 3.7), 6: (0.022, 0.0, -5.4), 7: (0.0, 0.0, 14.9), 8: (0.0, 0.0, -14.9),
}
MOTION_V5 = MOTION_LIVE  # name kept for callers
# Same, re-measured 2026-12-17 on the E3a train split only (live_fsm episodes before vh12, overhead GT with
# |gt_dt_ms| <= 60, ~19000 steps): turns are 16 deg, the arcs +3.9 / -6.3 deg. Not used by the live FSM path (the
# robot-frame memory keeps MOTION_LIVE); offered to the E3a pose filter as PoseParams(motion=MOTION_TRAIN).
MOTION_TRAIN = {
    0: (0.0, 0.0, 0.0), 1: (0.035, 0.0, -1.7), 2: (-0.033, 0.0, 1.7), 3: (0.0, 0.0, 16.15), 4: (0.0, 0.0, -16.1),
    5: (0.024, 0.0, 3.9), 6: (0.024, 0.0, -6.3), 7: (0.0, 0.0, 16.15), 8: (0.0, 0.0, -16.1),
}

# NetResearch hexa_percept camera model (SPEC v0.1.3, sim_s1_v2 fit)
CAM_X, CAM_Z = 0.035, 0.13
FOVY, PITCH = 41.0, -4.5
HFOV = 2 * math.degrees(math.atan(math.tan(math.radians(FOVY / 2)) * 4 / 3))
FRONT = 0.085
PUSHER_DEPTH, PUSHER_HALF_W = 0.10, 0.06   # can centre this close in front of the body edge rides in the pusher
N_OBJ = 6
OBJ_Z = [(0.0, 0.11)] * 4 + [(0.0, 0.15)] * 2


def sector8(ang_deg: float) -> int:
    return int(((ang_deg + 180.0) // 45.0) % 8)


def code_v0(pos, vis, pan: float, target_can: int, target_goal: int) -> int:
    """Same bits as NetResearch hexa_code.code_v0 (SPEC 4.1); pos [6,2], vis [6] (> 0.5 = visible)."""
    c = 0
    tx, ty = pos[target_can]
    if vis[target_can] > 0.5:
        c |= 1
        c |= sector8(math.degrees(math.atan2(ty, tx))) << 1
        d = math.hypot(tx, ty) - FRONT
        c |= (0 if d < 0.15 else 1 if d < 0.30 else 2 if d < 0.60 else 3) << 4
        for k in range(4):
            if k != target_can and vis[k] > 0.5:
                x, y = pos[k]
                if 0 < x - FRONT < 0.35 and abs(y) < 0.10:
                    c |= 1 << 6
                    break
    g = 4 + target_goal
    if vis[g] > 0.5:
        c |= 1 << 7
        a = math.degrees(math.atan2(pos[g][1], pos[g][0]))
        c |= (0 if a < -20 else 1 if a < 0 else 2 if a <= 20 else 3) << 8
    p = 3 if abs(pan) >= 60 else 0 if abs(pan) < 7.5 else 1 if pan > 0 else 2
    return c | (p << 10)


def dist_bin_h0(d: float) -> int:
    """Distance bins of the homing code h0 (NetResearch hexa_home.dist_bin)."""
    return 0 if d < 0.40 else 1 if d < 0.60 else 2 if d < 0.90 else 3


def code_h0(pos, vis, target_goal: int) -> int:
    """Same bits as NetResearch hexa_home.code_h0: goal A (task goal) bits 0-5, goal B bits 6-11."""
    c = 0
    for g, sh in ((4 + target_goal, 0), (5 - target_goal, 6)):
        if vis[g] > 0.5:
            x, y = pos[g]
            c |= (1 | sector8(math.degrees(math.atan2(y, x))) << 1 | dist_bin_h0(math.hypot(x, y)) << 4) << sh
    return c


def with_range(pos, dist) -> np.ndarray:
    """Encoder range head (v16 on, user 2026-12-11): keep each object's bearing from `pos` [6,2], take its distance
    (robot centre -> object) from `dist` [6] (hexa_percept dist_cls or dist_geo). Objects without a usable bearing or
    distance keep `pos`."""
    pos = np.asarray(pos, float).copy()
    dist = np.asarray(dist, float)
    r = np.hypot(pos[:, 0], pos[:, 1])
    ok = (r > 1e-3) & np.isfinite(dist) & (dist > 0)
    pos[ok] *= (dist[ok] / r[ok])[:, None]
    return pos


def in_view(rel, pan: float, tilt: float, z0: float, z1: float, margin_deg: float = 0.0) -> bool:
    """Object at robot-frame rel [2] inside the camera's field of view (NetResearch hexa_percept.in_view)."""
    dx, dy = rel[0] - CAM_X, rel[1]
    r = math.hypot(dx, dy)
    if r < 0.03:
        return False
    bearing = math.degrees(math.atan2(dy, dx)) - pan
    if abs(bearing) > HFOV / 2 + math.degrees(math.atan2(0.04, r)) - margin_deg:
        return False
    c = tilt + PITCH
    lo, hi = math.degrees(math.atan2(z0 - CAM_Z, r)), math.degrees(math.atan2(z1 - CAM_Z, r))
    return hi >= c - FOVY / 2 + margin_deg and lo <= c + FOVY / 2 - margin_deg


def ego_motion(pos: np.ndarray, action: int, cycles: float = 1.0) -> np.ndarray:
    """Shift robot-frame positions [n,2] by the robot's own motion for `action` held `cycles` gait cycles."""
    fwd, left, yaw = MOTION_V5.get(int(action), (0.0, 0.0, 0.0))
    fwd, left, yaw = fwd * cycles, left * cycles, math.radians(yaw * cycles)
    d = pos - np.array([fwd, left])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)


@dataclass
class MemoryParams:
    hit: float = 1.0          # log-odds gain for a matching sighting (times hit_obj[k])
    # per object (red, green, blue, yellow, goal A, goal B): how much one sighting of that object is worth. A colour the
    # encoder reports falsely more often is confirmed more slowly ("Gruen-Fader", user 2026-12-10).
    # Offline (70 live runs with overhead GT, v13/v14): the encoder reports green and yellow falsely most often
    # (24 % / 38 % of its sightings outside the view, red 3 %), so they need ~3 sightings instead of 2.
    hit_obj: tuple = (1.0, 0.7, 1.0, 0.7, 1.0, 1.0)
    miss: float = 0.35        # log-odds loss when expected in view but not seen
    conflict: float = 0.6     # log-odds loss when seen far from a confident memory
    decay: float = 0.05       # log-odds loss per step out of view (a single unconfirmed sighting fades in ~20 steps)
    on: float = 1.5           # held (reported while unseen) above this confidence
    off: float = 0.0          # held until it falls to this confidence
    lo: float = 0.0           # misses do not pile up below 'unknown': the next true sighting counts in full
    hi: float = 4.0
    blend: float = 0.5        # position weight of a matching sighting
    gate: float = 0.12        # match radius in m, plus gate_rel * distance
    gate_rel: float = 0.35
    # Live d06 (2026-12-11): far away the encoder's range jumps by 0.2-0.4 m from frame to frame (0.24/0.44/0.65 m for a
    # can at 0.85 m) while its bearing holds, so a sighting also matches when its bearing is within gate_deg.
    gate_deg: float = 25.0
    # Live d06 (2026-12-11, 4/10 instead of 7/10 without memory): waiting for a second sighting before reporting an object
    # loses the far target, which a turning robot often sees in a single frame (198 of 451 true sighting bursts in the
    # live data are one frame long, so are 173 of 248 false ones: duration does not separate them). So a sighting that
    # fits the memory is reported at once, as without memory; `on`/`off` only decide how long the memory HOLDS an object
    # that is not seen (dropouts, turned out of view): from `on` (2 sightings, green/yellow 3) until below `off`.
    pass_through: bool = True
    # The FSM (fsm_v8_scan30) answers every target sector with an ARC (forward + slow turn), also for a target behind the
    # robot, which the camera alone never reports. A held, unseen object is therefore reported only up to this bearing;
    # further round the FSM gets 'not visible' and searches by turning on the spot, as without memory.
    hold_max_deg: float = 60.0
    view_margin_deg: float = 4.0   # 'expected in view' only well inside the image
    # Live d14 task 7 (2026-12-12, v17a): the target walked out of the image to the side, the memory still held it straight
    # ahead (its percept had read the target too central), while another can was seen 7 cm from that remembered place; the
    # FSM kept steering at the 'target' and caught the other can. Two cans cannot stand on one spot: a held can that is not
    # seen this frame is dropped when another can is seen within clash_m of its remembered place. 0 switches this off.
    # Only a clear sighting (vis >= clash_vis) counts: in d10 task 6 the encoder read the true yellow target as green with
    # p 0.5-0.76 for a few frames, the wrong-target cases of d14 saw the other can with p >= 0.97.
    clash_m: float = 0.10
    clash_vis: float = 0.9


class ObjectMemory:
    """Remembered robot-frame positions and log-odds confidence for the 6 objects; one step per FSM step."""

    def __init__(self, params: MemoryParams | None = None):
        self.p = params or MemoryParams()
        self.reset()

    def reset(self) -> None:
        self.pos = np.zeros((N_OBJ, 2))
        self.conf = np.full(N_OBJ, self.p.lo)
        self.known = np.zeros(N_OBJ, bool)
        self.shown = np.zeros(N_OBJ, bool)
        self.held = np.zeros(N_OBJ, bool)
        self.fits = np.zeros(N_OBJ, bool)
        self.missed = np.zeros(N_OBJ, bool)   # last frame: expected in view but not seen

    def move(self, action: int, cycles: float = 1.0) -> None:
        """Apply the executed action's ego-motion (call after the action was sent).

        A can in the pusher funnel travels with the robot: it only turns with it, the forward part is not applied.
        Not when the last frame should have shown it and did not (live d06: a wrongly remembered close can otherwise
        stays 'in the pusher' for good and the FSM keeps trying to capture it).
        """
        moved = ego_motion(self.pos, action, cycles)
        x, y = self.pos[:4, 0] - FRONT, self.pos[:4, 1]
        carried = (x < PUSHER_DEPTH) & (np.abs(y) < PUSHER_HALF_W) & self.known[:4] & ~self.missed[:4]
        if carried.any():
            yaw = math.radians(MOTION_V5.get(int(action), (0.0, 0.0, 0.0))[2] * cycles)
            c, s = math.cos(yaw), math.sin(yaw)
            d = self.pos[:4][carried]
            moved[:4][carried] = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)
        self.pos = moved

    def observe(self, pos, vis, pan: float, tilt: float) -> tuple[np.ndarray, np.ndarray]:
        """Fold one frame's percept in; returns (remembered pos [6,2], visible-as-probability [6])."""
        p = self.p
        pos = np.asarray(pos, float)
        vis = np.asarray(vis, float)
        self.missed[:] = False
        for k in range(N_OBJ):
            seen = vis[k] > 0.5
            fits = False
            if seen:
                fits = True
                if not self.known[k]:
                    self.pos[k], self.conf[k], self.known[k] = pos[k], p.hit * p.hit_obj[k], True
                else:
                    if self._match(pos[k], self.pos[k]):
                        self.pos[k] = self.pos[k] + p.blend * (pos[k] - self.pos[k])
                        self.conf[k] = min(p.hi, self.conf[k] + p.hit * p.hit_obj[k])
                    elif not self.held[k] or not self._ahead(self.pos[k]):   # a held place out of the FSM's range
                        self.pos[k], self.conf[k] = pos[k], p.hit * p.hit_obj[k]   # loses against a fresh sighting
                    else:
                        fits = False
                        self.conf[k] = max(p.lo, self.conf[k] - p.conflict)
            elif self.known[k]:
                z0, z1 = OBJ_Z[k]
                if in_view(self.pos[k], pan, tilt, z0, z1, p.view_margin_deg):
                    self.missed[k] = True
                    self.conf[k] = max(p.lo, self.conf[k] - p.miss)
                else:
                    self.conf[k] = max(p.lo, self.conf[k] - p.decay)
            if self.held[k]:
                self.held[k] = self.conf[k] > p.off
            else:
                self.held[k] = self.conf[k] > p.on
            self.fits[k] = fits
        if p.clash_m > 0:
            for k in range(4):
                if self.held[k] and not self.fits[k] and any(
                        j != k and self.fits[j] and vis[j] >= p.clash_vis
                        and float(np.hypot(*(self.pos[j] - self.pos[k]))) < p.clash_m
                        for j in range(4)):
                    self.conf[k], self.held[k] = p.lo, False
        for k in range(N_OBJ):
            self.shown[k] = (self.held[k] and (self.fits[k] or self._ahead(self.pos[k]))) or (p.pass_through and self.fits[k])
        return self.pos.copy(), self.shown.astype(float)

    def _ahead(self, rel: np.ndarray) -> bool:
        return abs(math.degrees(math.atan2(rel[1], rel[0]))) <= self.p.hold_max_deg

    def _match(self, seen: np.ndarray, mem: np.ndarray) -> bool:
        p = self.p
        if float(np.hypot(*(seen - mem))) <= p.gate + p.gate_rel * float(np.hypot(*mem)):
            return True
        if p.gate_deg <= 0 or min(np.hypot(*seen), np.hypot(*mem)) < 0.05:
            return False
        da = math.degrees(math.atan2(seen[1], seen[0]) - math.atan2(mem[1], mem[0]))
        return abs((da + 180.0) % 360.0 - 180.0) <= p.gate_deg

    def code(self, pan: float, target_can: int, target_goal: int) -> int:
        return code_v0(self.pos, self.shown.astype(float), pan, target_can, target_goal)


# ------------------------------------------------------------------------------------------------------------------
# E3a world pose (wiki/19, SPEC v0.3 draft): where on the table am I? Geometric baseline, own camera and steps only.
# ------------------------------------------------------------------------------------------------------------------

# The two goals are the only fixed landmarks the encoder reports (objects 4, 5); table frame of the overhead camera.
GOALS_XY = np.array([[-0.75, 0.0], [0.75, 0.0]])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class PoseParams:
    # ego-motion per action and gait cycle (forward m, left m, yaw deg); None = MOTION_LIVE (the real robot). The
    # simulation passes its own table (sim.hexapush_sim.MOTION_V5).
    motion: dict | None = None
    # process noise per gait cycle; overhead 2026-12-16 (last 120 runs): forward sd ~1 cm, yaw sd 3 deg (5 deg turns)
    q_pos: float = 0.012
    q_pos_rel: float = 0.3      # plus this share of the commanded step length
    q_yaw_deg: float = 3.0
    q_yaw_rel: float = 0.3      # plus this share of the commanded turn
    # goal fix: bearing sd and range sd (range head cls is coarse far away)
    r_bear_deg: float = 6.0
    r_range: float = 0.03       # train-split grid 2026-12-17 (0.10 + 0.25 r was from before the range head)
    r_range_rel: float = 0.08
    # near field (SPEC v0.3 §7.2): the encoder's bearing of a close object is poor -> widen to near_bear_deg below near_m
    near_m: float = 0.22
    near_bear_deg: float = 30.0
    gate: float = 3.0           # Mahalanobis gate (per fix, 2 dof) — a fix further off is dropped as an outlier
    vis_min: float = 0.5
    # this many goal fixes in a row rejected by every hypothesis: the pose is lost (stalled at a rail, pushed, wrong
    # start) -> widen the covariance so the next fixes can pull it back
    lost_after: int = 4
    lost_pos: float = 0.10
    lost_yaw_deg: float = 20.0
    # no known start: robot near the table midpoint, heading unknown -> yaw hypotheses
    home_sd: float = 0.15
    n_yaw: int = 12
    # world can map
    can_blend: float = 0.5
    can_gate: float = 0.25
    can_hit: float = 1.0
    can_miss: float = 0.05      # per step without a sighting (slow fade out of view)
    can_view_miss: float = 0.55 # faster fade when expected squarely in the unobstructed 0.30-0.90 m FOV and unseen
    can_on: float = 1.0
    # cans as landmarks (SLAM-lite): a can mapped with conf >= can_fix_conf, outside the pusher, that is seen again near
    # its mapped place corrects the pose like a goal, with can_fix_scale x the goal noise (it may have been pushed)
    can_fix: bool = False
    can_fix_conf: float = 3.0
    can_fix_scale: float = 2.0


class _Hyp:
    __slots__ = ("m", "P", "logw")

    def __init__(self, m, P, logw=0.0):
        self.m, self.P, self.logw = np.asarray(m, float), np.asarray(P, float), logw


class PoseFilter:
    """Robot pose in the table frame (x, y, yaw) from executed steps (MOTION_LIVE) and goal sightings; plus a world map
    of the four cans built from the encoder's sightings through that pose. One EKF per yaw hypothesis; with a known
    start pose there is only one. `pose` is the best hypothesis' mean, `sigma` its position sd in m."""

    def __init__(self, params: PoseParams | None = None, init=None, correct: bool = True,
                 init_sd: tuple[float, float] = (0.02, 3.0)):
        """init: start pose (x, y, yaw rad) with sd init_sd (m, deg), e.g. the home prior (0, 0, yaw_home) with
        (0.15, 30); None: near the midpoint with unknown heading (n_yaw hypotheses)."""
        self.p = params or PoseParams()
        self.correct = correct
        p = self.p
        if init is not None:
            self.hyps = [_Hyp(init, np.diag([init_sd[0] ** 2, init_sd[0] ** 2, math.radians(init_sd[1]) ** 2]))]
        else:
            P0 = np.diag([p.home_sd ** 2, p.home_sd ** 2, math.radians(360 / p.n_yaw / 2) ** 2])
            self.hyps = [_Hyp([0.0, 0.0, _wrap(2 * math.pi * i / p.n_yaw)], P0.copy(), -math.log(p.n_yaw))
                         for i in range(p.n_yaw)]
        self.can_xy = np.zeros((4, 2))
        self.can_conf = np.zeros(4)
        self.can_seen = np.zeros(4, bool)
        self.can_age = np.full(4, 10 ** 6)    # steps since the last sighting
        self.anchored = init is not None and init_sd[0] <= 0.05   # pose_valid: known start or a goal fix taken
        self.fixes = 0
        self.rejects = 0
        self.rejects_in_row = 0
        self.relocalised = 0

    # -- state read-out -------------------------------------------------------------------------------------------
    def best(self) -> _Hyp:
        return max(self.hyps, key=lambda h: h.logw)

    @property
    def pose(self) -> np.ndarray:
        return self.best().m.copy()

    @property
    def pose_valid(self) -> bool:
        return self.anchored

    @property
    def cov(self) -> np.ndarray:
        return self.best().P.copy()

    @property
    def sigma(self) -> float:
        P = self.best().P
        return float(math.sqrt(max(P[0, 0], P[1, 1])))

    def cans_world(self) -> np.ndarray:
        return self.can_xy.copy()

    def cans_known(self) -> np.ndarray:
        return self.can_seen & (self.can_conf >= self.p.can_on)

    def cans_body(self) -> np.ndarray:
        x, y, yaw = self.pose
        d = self.can_xy - np.array([x, y])
        c, s = math.cos(yaw), math.sin(yaw)
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)

    # -- predict ----------------------------------------------------------------------------------------------------
    def move(self, action: int, cycles: float = 1.0) -> None:
        p = self.p
        fwd, left, dyaw = (p.motion or MOTION_LIVE).get(int(action), (0.0, 0.0, 0.0))
        fwd, left, dyaw = fwd * cycles, left * cycles, math.radians(dyaw * cycles)
        qp = (p.q_pos * cycles + p.q_pos_rel * math.hypot(fwd, left)) ** 2
        qy = (math.radians(p.q_yaw_deg) * cycles + p.q_yaw_rel * abs(dyaw)) ** 2
        for h in self.hyps:
            x, y, th = h.m
            c, s = math.cos(th), math.sin(th)
            h.m = np.array([x + c * fwd - s * left, y + s * fwd + c * left, _wrap(th + dyaw)])
            F = np.array([[1, 0, -s * fwd - c * left], [0, 1, c * fwd - s * left], [0, 0, 1]])
            h.P = F @ h.P @ F.T + np.diag([qp, qp, qy])
        self._carry(action, cycles)

    def _carry(self, action: int, cycles: float) -> None:
        """A can in the pusher funnel moves with the robot: re-place it in front of the robot's new pose.
        Never on BACKWARD/STOP (backing off releases the can rather than dragging it along)."""
        if int(action) in (0, 2) or cycles <= 0:
            return
        rel = self.cans_body_prev if hasattr(self, "cans_body_prev") else None
        if rel is None:
            return
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        for k in range(4):
            rx, ry = rel[k]
            if self.can_seen[k] and 0 < rx - FRONT < PUSHER_DEPTH and abs(ry) < PUSHER_HALF_W:
                self.can_xy[k] = [x + c * rx - s * ry, y + s * rx + c * ry]

    # -- correct ----------------------------------------------------------------------------------------------------
    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        """Fold one frame's percept in: goal sightings correct the pose, can sightings update the world can map."""
        p = self.p
        pos = np.asarray(pos, float)
        vis = np.asarray(vis, float)
        if self.correct:
            for g in range(2):
                if vis[4 + g] > p.vis_min:
                    self._fix(GOALS_XY[g], pos[4 + g])
            if p.can_fix and self.anchored:
                body = self.cans_body()
                for k in range(4):
                    bx, by = body[k]
                    in_pusher = 0 < bx - FRONT < PUSHER_DEPTH + 0.03 and abs(by) < PUSHER_HALF_W + 0.03
                    if (vis[k] > p.vis_min and self.can_seen[k] and self.can_conf[k] >= p.can_fix_conf
                            and not in_pusher and float(np.hypot(*(pos[k] - body[k]))) < p.can_gate):
                        self._fix(self.can_xy[k], pos[k], p.can_fix_scale, count=False)
            if len(self.hyps) > 1:
                self._prune()
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        self.can_age += 1
        for k in range(4):
            if vis[k] > p.vis_min:
                self.can_age[k] = 0
                rx, ry = pos[k]
                w = np.array([x + c * rx - s * ry, y + s * rx + c * ry])
                if self.can_seen[k] and float(np.hypot(*(w - self.can_xy[k]))) <= p.can_gate:
                    self.can_xy[k] += p.can_blend * (w - self.can_xy[k])
                    self.can_conf[k] = min(4.0, self.can_conf[k] + p.can_hit)
                elif not self.can_seen[k] or self.can_conf[k] < p.can_on:
                    self.can_xy[k], self.can_conf[k], self.can_seen[k] = w, p.can_hit, True
                else:
                    self.can_conf[k] = max(0.0, self.can_conf[k] - p.can_hit)
            elif self.can_seen[k]:
                decay = p.can_miss
                if self.anchored and p.can_view_miss > p.can_miss and abs(float(pan)) < 7.5:
                    dx, dy = self.can_xy[k, 0] - x, self.can_xy[k, 1] - y
                    rel = np.array([c * dx + s * dy, -s * dx + c * dy])
                    r = float(math.hypot(rel[0], rel[1]))
                    if 0.30 <= r <= 0.90 and in_view(rel, pan, tilt, *OBJ_Z[k], margin_deg=10.0):
                        b_k = math.atan2(rel[1], rel[0])
                        occluded = any(
                            j != k and vis[j] > p.vis_min
                            and float(math.hypot(pos[j, 0], pos[j, 1])) < r + 0.05
                            and abs(math.degrees(_wrap(math.atan2(pos[j, 1], pos[j, 0]) - b_k))) < 10.0
                            for j in range(4)
                        )
                        if not occluded:
                            decay = p.can_view_miss
                self.can_conf[k] = max(0.0, self.can_conf[k] - decay)
        self.cans_body_prev = self.cans_body()

    def _fix(self, goal_xy, rel, scale: float = 1.0, count: bool = True) -> None:
        p = self.p
        r_m = float(math.hypot(*rel))
        if r_m < 0.05:
            return
        z = np.array([r_m, math.atan2(rel[1], rel[0])])
        bear = p.near_bear_deg if r_m < p.near_m else p.r_bear_deg
        R = np.diag([(p.r_range + p.r_range_rel * r_m) ** 2, math.radians(bear) ** 2]) * scale ** 2
        used = False
        for h in self.hyps:
            x, y, th = h.m
            dx, dy = goal_xy[0] - x, goal_xy[1] - y
            q = dx * dx + dy * dy
            r = math.sqrt(q)
            zh = np.array([r, _wrap(math.atan2(dy, dx) - th)])
            H = np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]])
            S = H @ h.P @ H.T + R
            nu = z - zh
            nu[1] = _wrap(nu[1])
            Si = np.linalg.inv(S)
            d2 = float(nu @ Si @ nu)
            if d2 > p.gate ** 2:
                h.logw += -0.5 * p.gate ** 2   # outlier for this hypothesis: capped penalty
                continue
            K = h.P @ H.T @ Si
            h.m = h.m + K @ nu
            h.m[2] = _wrap(h.m[2])
            h.P = (np.eye(3) - K @ H) @ h.P
            h.logw += -0.5 * d2 - 0.5 * math.log(np.linalg.det(2 * math.pi * S))
            used = True
        if not count:
            return
        if used:
            self.fixes += 1
            self.rejects_in_row = 0
            self.anchored = True
        else:
            self.rejects += 1
            self.rejects_in_row += 1
            if self.rejects_in_row >= p.lost_after:
                widen = np.diag([p.lost_pos ** 2, p.lost_pos ** 2, math.radians(p.lost_yaw_deg) ** 2])
                for h in self.hyps:
                    h.P = h.P + widen
                self.rejects_in_row = 0
                self.relocalised += 1

    def _prune(self) -> None:
        mx = max(h.logw for h in self.hyps)
        for h in self.hyps:
            h.logw -= mx
        self.hyps = [h for h in self.hyps if h.logw > -20.0]
