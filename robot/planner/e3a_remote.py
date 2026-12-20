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

from robot.target_memory import OBJ_Z, in_view

from .contracts import to_body, wrap


def clear_in_view(rel: np.ndarray, pos: np.ndarray | None, vis: np.ndarray | None, k: int,
                  pan: float, tilt: float, vis_min: float = 0.5, r_min: float = 0.22, r_max: float = 0.90,
                  margin_deg: float = 10.0, occlude_deg: float = 10.0) -> bool:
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
            r_j = float(math.hypot(pos[j][0], pos[j][1]))
            if r_j < r + 0.05 and abs(math.degrees(wrap(math.atan2(pos[j][1], pos[j][0]) - b_k))) < occlude_deg:
                return False
    return True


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

    def update(self, head: dict, arrays: dict) -> None:
        """One hexa_e3a_step answer (header with pose_valid, arrays E3aState).
        Uses server pose/cov directly; seeds cans from server until tracked locally (server EKF assumes Q_can=0,
        which freezes pushed/moved cans at their old capture position)."""
        self.pose = np.asarray(arrays["pose_xy_yaw"], float).reshape(3)
        self.cov = np.asarray(arrays["cov_pose"], float).reshape(3, 3)
        self.pose_valid = bool(head.get("pose_valid", True))
        srv_cans = np.asarray(arrays["cans_world_xy"], float).reshape(4, 2)
        srv_age = np.asarray(arrays["can_age_steps"]).astype(int).reshape(4)
        for k in range(4):
            if not self._local_can[k]:
                self._cans[k] = srv_cans[k]
                self.can_age[k] = int(srv_age[k])
                if srv_age[k] == 0:
                    self._view_miss[k] = 0
                    self._cleared[k] = False

    def set_carried(self, k: int, offset_m: float = 0.135) -> None:
        """Move carried can k along with the robot pusher so release/drop leaves the map at the new spot."""
        if not self.pose_valid or not (0 <= k < 4):
            return
        x, y, th = self.pose
        self._cans[k] = [x + offset_m * math.cos(th), y + offset_m * math.sin(th)]
        self.can_age[k] = 0
        self._view_miss[k] = 0
        self._cleared[k] = False
        self._local_can[k] = True

    def clear_can(self, k: int) -> None:
        """Clear a stale/moved phantom can entry (e.g. robot reached mapped spot without seeing or capturing it)."""
        if 0 <= k < 4:
            self._cleared[k] = True
            self._local_can[k] = False
            self._view_miss[k] = 0

    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        # the stack's pan gate already dropped turned-head frames; a goal in view counts as a fix (as PoseFilter)
        if vis is None:
            return
        vis_a = np.asarray(vis, float)
        pos_a = np.asarray(pos, float) if pos is not None else None
        if abs(float(pan)) >= self.pan_max:
            return
        if np.any(vis_a[4:6] > self.vis_min):
            self.fixes += 1
        if not self.pose_valid:
            return
        x, y, th = self.pose
        ca, sa = math.cos(th), math.sin(th)
        sigma_yaw_deg = math.degrees(math.sqrt(max(float(self.cov[2, 2]), 0.0)))
        can_update_ok = (abs(float(pan)) < 7.5) or (sigma_yaw_deg <= self.pan_can_yaw_max_deg)
        for k in range(4):
            if self._local_can[k] and self.can_age[k] < 10 ** 6:
                self.can_age[k] += 1
            if vis_a[k] > self.vis_min and can_update_ok:
                self._view_miss[k] = 0
                self._cleared[k] = False
                if pos_a is not None:
                    px, py = float(pos_a[k, 0]), float(pos_a[k, 1])
                    r = math.hypot(px, py)
                    if 0.10 < r < 1.35:
                        wx = x + ca * px - sa * py
                        wy = y + sa * px + ca * py
                        if not self._local_can[k] or np.isnan(self._cans[k, 0]):
                            self._cans[k] = [wx, wy]
                        else:
                            jump = math.hypot(wx - self._cans[k, 0], wy - self._cans[k, 1])
                            alpha = 0.65 if jump > 0.14 else 0.35
                            self._cans[k, 0] += alpha * (wx - self._cans[k, 0])
                            self._cans[k, 1] += alpha * (wy - self._cans[k, 1])
                        self._local_can[k] = True
                        self.can_age[k] = 0
            elif (self.clear_misses > 0 and abs(float(pan)) < 7.5
                  and not np.isnan(self._cans[k, 0]) and not self._cleared[k]):
                rel = to_body(self.pose, self._cans[k])
                if clear_in_view(rel, pos_a, vis_a, k, float(pan), float(tilt), vis_min=self.vis_min):
                    self._view_miss[k] += 1
                    if self._view_miss[k] >= self.clear_misses:
                        self._cleared[k] = True
                        self._local_can[k] = False

    def move(self, action: int, cycles: float = 1.0) -> None:
        pass

    def cans_world(self) -> np.ndarray:
        return np.nan_to_num(self._cans, nan=0.0)

    def cans_known(self) -> np.ndarray:
        return (~np.isnan(self._cans[:, 0])) & (~self._cleared)
