"""Has the carried can arrived at the goal board? Judged by the goal distance the encoder measures, not by the map alone.

The map is wrong by 10-15 cm next to the board, more than the 10 cm that count as delivered. The range head is off by about
3 cm there (17 live runs and 80 simulated ones, 2026-12-23; ProveNet wiki/20 §9). So:

    arrived      the can is in the pusher and the goal was measured within reach, or
                 the map says so and the goal was measured close by a moment ago
    standstill   the robot walks forward but the goal does not come closer: it pushes against the board, legs slipping.
                 No proof of arrival of its own (it added nothing), but the pose memory must not count these steps.

Raw image change does not show standstill: the legs keep going and the camera rocks with them.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from robot.language.geometry import CAN_R, GOAL_MAX, GRIPPER_AHEAD

from .contracts import ARC_LEFT, ARC_RIGHT, FORWARD, LOOK_GOAL_A

REACH_M = GRIPPER_AHEAD + CAN_R + GOAL_MAX      # robot centre -> goal with the can at the limit of "near", head-on
READ_ERR_M = 0.03                               # typical reading error of the range head close to the board
AHEAD_DEG = 45.0
FRESH, RECENT = 3, 6                            # frames
WALK_STEPS = 4                                  # standstill window
PROGRESS_M = 0.01                               # per step; a walking step is about 0.03
VIS_MIN = 0.5


class GoalRange:
    """Distance and bearing of one goal over the last frames; frames without a sighting stay empty."""

    def __init__(self):
        self.goal: int | None = None
        self.seen: deque = deque(maxlen=max(RECENT, WALK_STEPS + 1))        # (distance, bearing) or None
        self.walked: deque = deque(maxlen=WALK_STEPS)                       # action before each frame was a forward step

    def reset(self, goal: int | None) -> None:
        self.goal = goal
        self.seen.clear()
        self.walked.clear()

    def add(self, pos, vis, pan: float, prev_action: int | None) -> None:
        if self.goal is None:
            return
        k, s = LOOK_GOAL_A + self.goal, None
        if vis is not None and abs(float(pan)) <= 1.0 and vis[k] > VIS_MIN:
            s = (math.hypot(*pos[k]), abs(math.atan2(pos[k][1], pos[k][0])))
        self.seen.append(s)
        self.walked.append(prev_action in (FORWARD, ARC_LEFT, ARC_RIGHT))

    def _median(self, n: int, i: int) -> float:
        v = [s[i] for s in list(self.seen)[-n:] if s is not None]
        return float(np.median(v)) if v else math.inf

    def arrived(self, map_says_so: bool) -> bool:
        """Call only while the pusher confirms the can."""
        if self._median(FRESH, 0) <= REACH_M and self._median(FRESH, 1) <= math.radians(AHEAD_DEG):
            return True
        return map_says_so and self._median(RECENT, 0) <= REACH_M + READ_ERR_M

    def standstill(self) -> bool:
        if len(self.walked) < WALK_STEPS or not all(self.walked) or len(self.seen) <= WALK_STEPS:
            return False
        v = [(i, s[0]) for i, s in enumerate(list(self.seen)[-WALK_STEPS - 1:]) if s is not None]
        if len(v) < 3 or v[-1][1] > REACH_M + 2 * READ_ERR_M:
            return False
        return -np.polyfit(*zip(*v), 1)[0] < PROGRESS_M


__all__ = ["GoalRange", "REACH_M"]
