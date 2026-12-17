"""PlannerStack: E3a (robot.target_memory.PoseFilter) -> E3b expert -> E2 compass -> E1 veto; E0 stays with the caller.

    stack = PlannerStack(expert, pose_filter)
    a = stack.step(pos, vis, head_pan_deg, capture_state)     # percept of this frame (robot frame, range head applied)
    ... E0 shield, execute a' ...
    stack.executed(a', cycles)                                  # ego-motion of what was really executed
"""

from __future__ import annotations

import math

import numpy as np

from robot.target_memory import PoseFilter

from .contracts import LOCOMOTION, CaptureState, E3aState
from .e1_veto import Veto
from .e2_compass import Compass


class PlannerStack:
    def __init__(self, expert, pose_filter: PoseFilter | None = None, compass: Compass | None = None,
                 veto: Veto | None = None):
        self.expert = expert
        self.pf = pose_filter or PoseFilter()
        self.e2, self.e1 = compass or Compass(), veto or Veto()
        self.since_fix = 0
        self.last = None            # (subgoal, proposed, final, veto reason)

    def state(self, pan: float, vis=None, pos=None) -> E3aState:
        pf = self.pf
        gb = [None, None]
        if vis is not None:
            for g in range(2):
                if vis[4 + g] > 0.5 and math.hypot(*pos[4 + g]) > 0.3:
                    gb[g] = math.degrees(math.atan2(pos[4 + g][1], pos[4 + g][0]))
        return E3aState(pose_xy_yaw=pf.pose, pose_valid=pf.pose_valid, cov_pose=pf.cov,
                        cans_world_xy=pf.cans_world(), can_known=pf.cans_known(), can_age_steps=pf.can_age.copy(),
                        head_pan_deg=float(pan), goal_bearing_deg=tuple(gb), steps_since_goal_fix=self.since_fix)

    def step(self, pos, vis, pan: float, cs: CaptureState, tilt: float = 0.0) -> int:
        f0 = self.pf.fixes
        self.pf.observe(pos, vis, pan, tilt)
        self.since_fix = 0 if self.pf.fixes > f0 else self.since_fix + 1
        st = self.state(pan, vis, pos)
        sg = self.expert.step(st, cs)
        a0 = self.e2.step(sg, st)
        a, why = self.e1.filter(a0, sg, st, cs)
        self.last = (sg, a0, a, why)
        return a

    def executed(self, a: int, cycles: float = 1.0) -> None:
        """a: the action E0 let through (ego-motion for E3a; a blocked walk feeds E1's stall escape)."""
        if self.last is not None:
            self.e1.executed(self.last[2], a)
            if self.e1.escape:
                self.expert.wp = None                  # give up the waypoint, as HomeOverhead
        self.pf.move(a, cycles if a in LOCOMOTION else 0.0)


__all__ = ["PlannerStack", "CaptureState", "np"]
