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

import numpy as np


class RemotePose:
    def __init__(self, vis_min: float = 0.5):
        self.vis_min = vis_min
        self.pose = np.zeros(3)
        self.cov = np.diag([0.15 ** 2, 0.15 ** 2, 0.5 ** 2])
        self.pose_valid = False
        self.fixes = 0
        self.can_age = np.full(4, 10 ** 6, int)
        self._cans = np.full((4, 2), np.nan)

    def update(self, head: dict, arrays: dict) -> None:
        """One hexa_e3a_step answer (header with pose_valid, arrays E3aState)."""
        self.pose = np.asarray(arrays["pose_xy_yaw"], float).reshape(3)
        self.cov = np.asarray(arrays["cov_pose"], float).reshape(3, 3)
        self.pose_valid = bool(head.get("pose_valid", True))
        self._cans = np.asarray(arrays["cans_world_xy"], float).reshape(4, 2)
        self.can_age = np.asarray(arrays["can_age_steps"]).astype(int).reshape(4)

    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        # the stack's pan gate already dropped turned-head frames; a goal in view counts as a fix (as PoseFilter)
        if vis is not None and np.any(np.asarray(vis)[4:6] > self.vis_min):
            self.fixes += 1

    def move(self, action: int, cycles: float = 1.0) -> None:
        pass

    def cans_world(self) -> np.ndarray:
        return np.nan_to_num(self._cans, nan=0.0)

    def cans_known(self) -> np.ndarray:
        return ~np.isnan(self._cans[:, 0])
