"""Can guard for the home phase (user 2026-12-12, live d19): the homing FSM knows only the goals, never the cans.

Live d17-d19 the robot walked into cans on its way home: the can it had just released (it backs off 3 steps, sees the
goal behind the can and arcs straight back into it, "half in the pusher") and foreign cans standing between it and the
goal (blue shoved 24-73 cm). Nothing stopped it: the pixel can_in_pusher bit is bound to the target colour since
--pixel-target-color, and the h0 code has no obstacle bit.

The guard only replaces the action the FSM proposes; safety bits, codes and the FSM itself stay as they are.
    ahead      a can the encoder sees (vis > vis_min) in the corridor in front of the pusher (robot frame
               x - FRONT < ahead_m, |y| < half_w): FORWARD / ARC_* become a turn away from it
               (can on the left -> TURN_RIGHT), so the FSM looks for the goal past the can
    in pusher  the colour-free pixel can_in_pusher bit (any can) in the home phase: BACKWARD, the robot never carries
               a can home; the next frames turn away via 'ahead'
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot.target_memory import FRONT
from sim.safety_detector import (ACTION_ARC_LEFT, ACTION_ARC_RIGHT, ACTION_BACKWARD, ACTION_FORWARD, ACTION_TURN_LEFT,
                                 ACTION_TURN_RIGHT)

ADVANCING = (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)


@dataclass
class CanGuardParams:
    ahead_m: float = 0.25      # corridor length in front of the body edge
    half_w: float = 0.10       # corridor half width: pusher half width 6 cm + can radius 3.3 cm + margin
    vis_min: float = 0.5
    back_on_pixel: bool = True


class CanGuard:
    def __init__(self, params: CanGuardParams | None = None):
        self.p = params or CanGuardParams()
        self.fired_ahead = 0
        self.fired_pusher = 0

    def blocking_can(self, pos, vis) -> int | None:
        """Index of the nearest seen can in the corridor ahead, or None."""
        pos, vis = np.asarray(pos, float), np.asarray(vis, float)
        best, best_x = None, None
        for k in range(4):
            if vis[k] <= self.p.vis_min:
                continue
            x, y = pos[k]
            if -0.02 < x - FRONT < self.p.ahead_m and abs(y) < self.p.half_w and (best_x is None or x < best_x):
                best, best_x = k, x
        return best

    def filter(self, action: int, pos, vis, can_in_pusher_any: bool) -> tuple[int, str | None]:
        """Action to execute instead of the FSM's `action`, plus the reason ('pusher' / 'ahead') or None."""
        if self.p.back_on_pixel and can_in_pusher_any and action != ACTION_BACKWARD:
            self.fired_pusher += 1
            return ACTION_BACKWARD, "pusher"
        if action in ADVANCING and pos is not None and vis is not None:
            k = self.blocking_can(pos, vis)
            if k is not None:
                self.fired_ahead += 1
                return (ACTION_TURN_RIGHT if float(np.asarray(pos, float)[k][1]) >= 0.0 else ACTION_TURN_LEFT), "ahead"
        return action, None
