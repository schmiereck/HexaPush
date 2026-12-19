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
                 veto: Veto | None = None, fix_pan_max_deg: float | None = None):
        """fix_pan_max_deg: frames with |head pan| at or above this give E3a no fixes (goal or can); ego-motion still
        runs. v17t bearings are camera-relative under pan (sim ~1x, live ~0.5x the pan), so live uses 7.5 (SPEC 0.3.1
        architect condition 2026-12-17)."""
        self.expert = expert
        self.pf = pose_filter or PoseFilter()
        self.e2, self.e1 = compass or Compass(), veto or Veto()
        self.fix_pan_max_deg = fix_pan_max_deg
        self.since_fix = 0
        self.last = None            # (subgoal, proposed, final, veto reason)
        self._seen = (None, None)   # (pos, vis) of the last observed frame, None if gated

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

    def observe(self, pos, vis, pan: float, tilt: float = 0.0) -> bool:
        """E3a update from this frame; False if the pan gate dropped it. Passive use (capture, release) calls only this
        and executed()."""
        if self.fix_pan_max_deg is not None and abs(float(pan)) >= self.fix_pan_max_deg:
            self._seen = (None, None)
            self.since_fix += 1
            return False
        f0 = self.pf.fixes
        self.pf.observe(pos, vis, pan, tilt)
        self.since_fix = 0 if self.pf.fixes > f0 else self.since_fix + 1
        self._seen = (pos, vis)
        return True

    def decide(self, pan: float, cs: CaptureState) -> int:
        pos, vis = self._seen
        if cs.pixel_target_in_pusher and hasattr(self.pf, "set_carried") and hasattr(self.expert, "tc"):
            self.pf.set_carried(int(self.expert.tc))
        st = self.state(pan, vis, pos)
        sg = self.expert.step(st, cs)
        if sg.clear_can >= 0 and hasattr(self.pf, "clear_can"):
            self.pf.clear_can(int(sg.clear_can))
        a0 = self.e2.step(sg, st)
        a, why = self.e1.filter(a0, sg, st, cs)
        self.last = (sg, a0, a, why)
        return a

    def step(self, pos, vis, pan: float, cs: CaptureState, tilt: float = 0.0) -> int:
        self.observe(pos, vis, pan, tilt)
        return self.decide(pan, cs)

    def executed(self, a: int, cycles: float = 1.0) -> None:
        """a: the action E0 let through (ego-motion for E3a; a blocked walk feeds E1's stall escape)."""
        if self.last is not None:
            self.e1.executed(self.last[2], a)
            if self.e1.escape:
                self.expert.wp = None                  # give up the waypoint, as HomeOverhead
        self.pf.move(a, cycles if a in LOCOMOTION else 0.0)


__all__ = ["PlannerStack", "CaptureState", "np"]
