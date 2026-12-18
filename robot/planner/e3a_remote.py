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
                  pan: float, tilt: float, vis_min: float = 0.5, r_min: float = 0.30, r_max: float = 0.90,
                  margin_deg: float = 10.0, occlude_deg: float = 10.0) -> bool:
    """True when a mapped can at body-frame `rel` sits squarely in the unobstructed mid-range camera sweet spot
    (0.30-0.90 m, >= 10 deg inside image edges, not occluded behind another seen can) so missing it counts as
    negative evidence."""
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
    def __init__(self, vis_min: float = 0.5, pan_max: float = 7.5, clear_misses: int = 6):
        self.vis_min = float(vis_min)
        self.pan_max = float(pan_max)
        self.clear_misses = int(clear_misses)
        self.pose = np.zeros(3)
        self.cov = np.diag([0.15 ** 2, 0.15 ** 2, 0.5 ** 2])
        self.pose_valid = False
        self.fixes = 0
        self.can_age = np.full(4, 10 ** 6, int)
        self._cans = np.full((4, 2), np.nan)
        self._view_miss = np.zeros(4, int)
        self._cleared = np.zeros(4, bool)

    def update(self, head: dict, arrays: dict) -> None:
        """One hexa_e3a_step answer (header with pose_valid, arrays E3aState)."""
        self.pose = np.asarray(arrays["pose_xy_yaw"], float).reshape(3)
        self.cov = np.asarray(arrays["cov_pose"], float).reshape(3, 3)
        self.pose_valid = bool(head.get("pose_valid", True))
        self._cans = np.asarray(arrays["cans_world_xy"], float).reshape(4, 2)
        self.can_age = np.asarray(arrays["can_age_steps"]).astype(int).reshape(4)
        # A fresh server sighting re-activates any previously cleared can entry
        fresh = self.can_age == 0
        self._view_miss[fresh] = 0
        self._cleared[fresh] = False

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
        if not self.pose_valid or self.clear_misses <= 0:
            return
        for k in range(4):
            if vis_a[k] > self.vis_min:
                self._view_miss[k] = 0
                self._cleared[k] = False
            elif not np.isnan(self._cans[k, 0]) and not self._cleared[k]:
                rel = to_body(self.pose, self._cans[k])
                if clear_in_view(rel, pos_a, vis_a, k, float(pan), float(tilt), vis_min=self.vis_min):
                    self._view_miss[k] += 1
                    if self._view_miss[k] >= self.clear_misses:
                        self._cleared[k] = True

    def move(self, action: int, cycles: float = 1.0) -> None:
        pass

    def cans_world(self) -> np.ndarray:
        return np.nan_to_num(self._cans, nan=0.0)

    def cans_known(self) -> np.ndarray:
        return (~np.isnan(self._cans[:, 0])) & (~self._cleared)
