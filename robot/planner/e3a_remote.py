"""E3a from the policy server (NetResearch E3aH1 / E3aB1, ops hexa_e3a_reset / hexa_e3a_step) behind the PoseFilter
interface PlannerStack uses.

The server runs the encoder and the E3a itself on the raw frame; the caller hands each step's answer to `update()`
before `PlannerStack.observe()`. `observe()` here only counts goal fixes (for steps_since_goal_fix), `move()` is a
no-op: the server gets the executed action with the next frame (prev, cycles).

    rp = RemotePose()
    st = PlannerStack(expert, rp, fix_pan_max_deg=7.5)
    per frame:  rp.update(header, arrays)  ->  st.observe(pos, vis, pan, tilt)  ->  ...  ->  st.executed(a, cyc)
"""

from __future__ import annotations

import math

import numpy as np

from robot.target_memory import MOTION_TRAIN, OBJ_Z, in_view

from .contracts import to_body, wrap


def clear_in_view(rel: np.ndarray, pos: np.ndarray | None, vis: np.ndarray | None, k: int,
                  pan: float, tilt: float, vis_min: float = 0.5, r_min: float = 0.22, r_max: float = 0.90,
                  margin_deg: float = 10.0, occlude_deg: float = 10.0, overlap_m: float = 0.075) -> bool:
    """True when a mapped can at body-frame `rel` sits squarely in the unobstructed mid/near-range camera sweet spot
    (0.22-0.90 m, >= 10 deg inside image edges, not occluded behind another seen can) so missing it counts as
    negative evidence (r_min lowered 0.30->0.22 after live vg3 Run 4 100-step close phantom search)."""
    r = float(math.hypot(rel[0], rel[1]))
    if not (r_min <= r <= r_max):
        return False
    if not in_view(rel, pan, tilt, *OBJ_Z[k], margin_deg=margin_deg):
        return False
    if pos is not None and vis is not None:
        b_k = math.atan2(rel[1], rel[0])
        for j in range(4):
            if j == k or vis[j] <= vis_min:
                continue
            # Two 6.6-cm cans cannot occupy the same spot: a seen can within `overlap_m` of `rel` is a color-swap
            # contradiction rather than an occluder in front of `k` (live vh8 L1).
            if math.hypot(float(pos[j][0]) - float(rel[0]), float(pos[j][1]) - float(rel[1])) < overlap_m:
                continue
            r_j = float(math.hypot(pos[j][0], pos[j][1]))
            if r_j < r - 0.05 and abs(math.degrees(wrap(math.atan2(pos[j][1], pos[j][0]) - b_k))) < occlude_deg:
                return False
    return True


def _in_camera_cone(px: float, py: float, pan_deg: float) -> bool:
    """True when a body-frame detection (px, py) lies within the physical camera forward FOV cone (rejects impossible
    side/rear hallucinations like +92 deg or -146 deg seen in live vh8 L1/L3)."""
    b_deg = math.degrees(math.atan2(py, px))
    if abs(pan_deg) < 7.5:
        return px > 0.05 and abs(b_deg) <= 55.0
    # Under head pan, actual pan is ~0.64x (live/v7) to 1.0x (v5/v6) of commanded pan; accept the union +-55 deg.
    center = 0.75 * pan_deg
    err = abs(math.degrees(wrap(math.radians(b_deg - center))))
    return err <= 65.0


class RemotePose:
    def __init__(self, vis_min: float = 0.5, pan_max: float = 7.5, clear_misses: int = 6,
                 pan_can_yaw_max_deg: float = 15.0):
        self.vis_min = float(vis_min)
        self.pan_max = float(pan_max)
        self.clear_misses = int(clear_misses)
        # NetResearch vh6 offline finding: writing panned (|pan|>=7.5) can sightings while yaw uncertainty is high
        # smears the world can map; gate panned can updates on sigma_yaw_deg <= pan_can_yaw_max_deg (goals stay open).
        self.pan_can_yaw_max_deg = float(pan_can_yaw_max_deg)
        self.pose = np.zeros(3)
        self.cov = np.diag([0.15 ** 2, 0.15 ** 2, 0.5 ** 2])
        self.pose_valid = False
        self.fixes = 0
        self.can_age = np.full(4, 10 ** 6, int)
        self._cans = np.full((4, 2), np.nan)
        self._view_miss = np.zeros(4, int)
        self._cleared = np.zeros(4, bool)
        self._local_can = np.zeros(4, bool)  # True once tracked locally (responsive to moved/pushed cans)
        # A sighting far from the known place of a can: where, and how many in a row agreed (0 = none waiting)
        self._far, self._far_n = np.full((4, 2), np.nan), np.zeros(4, int)
        self._carried_k = -1                 # can carried on the previous decide(); cleared on each observe()
        self.pending: tuple | None = None    # new pose + sigma the server still has to be told (hexa_e3a_reset)

    def reanchor(self, pose, sigma, cans: dict[int, tuple[float, float]]) -> None:
        """The robot now knows better where it is: new pose, and only these cans; the old map lies in the wrong place."""
        self.pose, self.cov, self.pose_valid = np.asarray(pose, float).copy(), np.diag(np.asarray(sigma, float) ** 2), True
        self.pending = (self.pose.copy(), np.asarray(sigma, float))
        self._cans[:], self.can_age[:], self._view_miss[:], self._carried_k = np.nan, 10 ** 6, 0, -1
        self._local_can[:], self._cleared[:], self._far_n[:] = False, False, 0
        for k, xy in cans.items():
            self._cans[k], self.can_age[k], self._local_can[k] = xy, 0, True

    def update(self, head: dict, arrays: dict) -> None:
        """One hexa_e3a_step answer (header with pose_valid, arrays E3aState).
        Uses server pose/cov directly; seeds cans from server until tracked locally (server EKF assumes Q_can=0,
        which freezes pushed/moved cans at their old capture position)."""
        self.pose = np.asarray(arrays["pose_xy_yaw"], float).reshape(3)
        self.cov = np.asarray(arrays["cov_pose"], float).reshape(3, 3)
        self.pose_valid = bool(head.get("pose_valid", True))
        srv_cans = np.asarray(arrays["cans_world_xy"], float).reshape(4, 2)
        srv_age = np.asarray(arrays["can_age_steps"]).astype(int).reshape(4)
        x, y, th = self.pose
        cx = x + 0.135 * math.cos(th)
        cy = y + 0.135 * math.sin(th)
        for k in range(4):
            if not self._local_can[k]:
                sx, sy = float(srv_cans[k, 0]), float(srv_cans[k, 1])
                invalid_ghost = (not np.isnan(sx)) and (
                    (self._cleared[k] and math.hypot(sx - x, sy - y) < 0.11)
                    or (self._carried_k >= 0 and k != self._carried_k and math.hypot(sx - cx, sy - cy) < 0.09)
                )
                if invalid_ghost:
                    continue
                self._cans[k] = srv_cans[k]
                self.can_age[k] = int(srv_age[k])
                if srv_age[k] == 0:
                    self._view_miss[k] = 0
                    self._cleared[k] = False

    def set_carried(self, k: int, offset_m: float = 0.135) -> None:
        """Move carried can k along with the robot pusher so release/drop leaves the map at the new spot, and clear
        any physically overlapping foreign ghost can (< 9 cm from the carried can or < 11 cm inside the robot body)."""
        if not self.pose_valid or not (0 <= k < 4):
            return
        x, y, th = self.pose
        cx = x + offset_m * math.cos(th)
        cy = y + offset_m * math.sin(th)
        self._cans[k] = [cx, cy]
        self.can_age[k] = 0
        self._view_miss[k] = 0
        self._cleared[k] = False
        self._local_can[k] = True
        self._far_n[k] = 0
        self._carried_k = int(k)
        for j in range(4):
            if j == k or self._cleared[j] or np.isnan(self._cans[j, 0]):
                continue
            d_car = math.hypot(float(self._cans[j, 0]) - cx, float(self._cans[j, 1]) - cy)
            d_rob = math.hypot(float(self._cans[j, 0]) - x, float(self._cans[j, 1]) - y)
            if d_car < 0.09 or d_rob < 0.11:
                self._cleared[j] = True
                self._local_can[j] = False
                self._view_miss[j] = 0

    def clear_can(self, k: int) -> None:
        """Clear a stale/moved phantom can entry (e.g. robot reached mapped spot without seeing or capturing it)."""
        if 0 <= k < 4:
            self._cleared[k] = True
            self._local_can[k] = False
            self._view_miss[k] = 0
            self._far_n[k] = 0
            if self._carried_k == k:
                self._carried_k = -1

    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        # the stack's pan gate already dropped turned-head frames; a goal in view counts as a fix (as PoseFilter)
        carried_prev = self._carried_k
        self._carried_k = -1
        if vis is None:
            return
        vis_a = np.asarray(vis, float)
        pos_a = np.asarray(pos, float) if pos is not None else None
        pan_f = float(pan)
        if abs(pan_f) >= self.pan_max:
            return
        if np.any(vis_a[4:6] > self.vis_min):
            self.fixes += 1
        if not self.pose_valid:
            return
        x, y, th = self.pose
        ca, sa = math.cos(th), math.sin(th)
        panned = abs(pan_f) >= 7.5
        sigma_yaw_deg = math.degrees(math.sqrt(max(float(self.cov[2, 2]), 0.0)))
        can_update_ok = (not panned) or (sigma_yaw_deg <= self.pan_can_yaw_max_deg)
        # Minimum detection distance: panned close sightings (< 0.22 m) hit the robot's own legs/pusher/carried can.
        r_min_det = 0.22 if panned else 0.10
        overlap_m = 0.075
        miss_thr = self.clear_misses if self.clear_misses > 0 else 6
        for k in range(4):
            if self._local_can[k] and self.can_age[k] < 10 ** 6:
                self.can_age[k] += 1
        contradicted = [False] * 4
        # Pass 1: validated visible sightings (symmetric order before Pass 2 clear_in_view)
        for k in range(4):
            if not (vis_a[k] > self.vis_min and can_update_ok):
                continue
            if pos_a is None:
                self._view_miss[k] = 0
                self._cleared[k] = False
                continue
            px, py = float(pos_a[k, 0]), float(pos_a[k, 1])
            r = math.hypot(px, py)
            if not (r_min_det < r < 1.35) or not _in_camera_cone(px, py, pan_f):
                continue
            # While carrying another can in the pusher (+0.135, 0), ignore close foreign color-swap sightings
            if carried_prev >= 0 and k != carried_prev and math.hypot(px - 0.135, py) < 0.09:
                continue
            wx = x + ca * px - sa * py
            wy = y + sa * px + ca * py
            # Symmetric non-overlap guard (two 6.6-cm cans cannot occupy the same spot):
            # a single-frame color-swap onto a freshly mapped unseen can contradicts it instead of stacking a ghost.
            blocked_by_fresh = False
            for j in range(4):
                if j == k or self._cleared[j] or np.isnan(self._cans[j, 0]) or vis_a[j] > self.vis_min:
                    continue
                if math.hypot(wx - float(self._cans[j, 0]), wy - float(self._cans[j, 1])) < overlap_m:
                    if not panned:
                        contradicted[j] = True
                        self._view_miss[j] += 2
                        if self._view_miss[j] >= miss_thr:
                            self._cleared[j] = True
                            self._local_can[j] = False
                            self._view_miss[j] = 0
                            continue
                    if self.can_age[j] <= 3:
                        blocked_by_fresh = True
            if blocked_by_fresh:
                continue
            # Far from its known place a can counts only from the second sighting in a row that agrees: single ones are mostly
            # another can taken for this one and wiped out a right place (ProveNet wiki/20 13.36).
            if self._local_can[k] and not self._cleared[k] and not np.isnan(self._cans[k, 0]) and \
                    math.hypot(wx - float(self._cans[k, 0]), wy - float(self._cans[k, 1])) > 0.22:
                same = self._far_n[k] > 0 and math.hypot(wx - self._far[k, 0], wy - self._far[k, 1]) < 0.10
                self._far_n[k], self._far[k] = (self._far_n[k] + 1 if same else 1), (wx, wy)
                if self._far_n[k] < 2:
                    continue
            self._far_n[k] = 0
            self._view_miss[k] = 0
            self._cleared[k] = False
            if not self._local_can[k] or np.isnan(self._cans[k, 0]):
                self._cans[k] = [wx, wy]
            else:
                jump = math.hypot(wx - float(self._cans[k, 0]), wy - float(self._cans[k, 1]))
                if jump > 0.22:
                    # Large jump: replace directly instead of interpolating through empty space or the robot body.
                    self._cans[k] = [wx, wy]
                else:
                    alpha = 0.65 if jump > 0.14 else 0.35
                    nx = float(self._cans[k, 0]) + alpha * (wx - float(self._cans[k, 0]))
                    ny = float(self._cans[k, 1]) + alpha * (wy - float(self._cans[k, 1]))
                    if math.hypot(nx - x, ny - y) < 0.11 and r >= 0.11:
                        nx, ny = wx, wy
                    self._cans[k] = [nx, ny]
            self._local_can[k] = True
            self.can_age[k] = 0
        # Pass 2: unobstructed FOV negative evidence for unseen cans not already contradicted in Pass 1
        if self.clear_misses > 0 and not panned:
            for k in range(4):
                if (vis_a[k] > self.vis_min and can_update_ok) or contradicted[k]:
                    continue
                if not np.isnan(self._cans[k, 0]) and not self._cleared[k]:
                    rel = to_body(self.pose, self._cans[k])
                    if clear_in_view(rel, pos_a, vis_a, k, pan_f, float(tilt), vis_min=self.vis_min):
                        self._view_miss[k] += 1
                        if self._view_miss[k] >= self.clear_misses:
                            self._cleared[k] = True
                            self._local_can[k] = False

    def move(self, action: int, cycles: float = 1.0) -> None:
        """The server gets the action with the next frame. Only a pose it has not been told yet is carried along here: it
        takes that pose as the one of the next frame."""
        if self.pending is None:
            return
        p, (dx, dy, dyaw) = self.pending[0], (float(v) * cycles for v in MOTION_TRAIN.get(int(action), (0.0, 0.0, 0.0)))
        c, s = math.cos(p[2]), math.sin(p[2])
        self.pending = (np.array([p[0] + c * dx - s * dy, p[1] + s * dx + c * dy, wrap(p[2] + math.radians(dyaw))]),
                        self.pending[1])

    def cans_world(self) -> np.ndarray:
        return np.nan_to_num(self._cans, nan=0.0)

    def cans_known(self) -> np.ndarray:
        return (~np.isnan(self._cans[:, 0])) & (~self._cleared)
