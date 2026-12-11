"""Home check ("Kontrollblick", user 2026-12-11): verify the home FSM's stop by looking back at the near goal.

The home FSM (h0 code) stops when the far goal reads distance bin 2 (0.6-0.9 m) straight ahead. The v14 encoder's
range saturates near 1 m (a goal 1.0-1.2 m away reads ~0.97 m, its 10 % quantile ~0.8 m), so the robot sometimes stops
30-40 cm short of the midpoint (live d07: 28 / 37 / 43 cm). The goal behind it, the episode's goal A, is near in
exactly those cases, and near goals are read well (0.6-0.9 m: median within ~3 cm).

So, once the home FSM has stopped:
    turn     turn on the spot until goal A is seen within `ahead_deg` of straight ahead (at most `max_turn` steps)
    adjust   read goal A's distance from hexa_percept (median of the last `window` sightings); walk FORWARD while it is
             more than `tol` beyond `target`, BACKWARD while it is closer, until within `tol` (at most `max_adjust`
             steps); a goal that drifts off to the side is re-centred with a turn
    done     hand control back to the home FSM (reset to its initial state), which turns round and faces goal B again
The check runs once per episode. If goal A is never found or the budget runs out it gives up and hands back unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

ACTION_FORWARD, ACTION_BACKWARD, ACTION_TURN_LEFT, ACTION_TURN_RIGHT = 1, 2, 3, 4


@dataclass
class HomeCheck:
    target: float = 0.75       # body centre -> goal centre at the midpoint (goals at x = -0.75 / +0.75)
    tol: float = 0.08
    ahead_deg: float = 20.0
    max_turn: int = 16         # 16 x 14.9 deg: more than a full half turn plus margin
    max_adjust: int = 14       # ~3 cm per step: up to ~40 cm
    window: int = 3
    turn_action: int = ACTION_TURN_LEFT
    state: str = "idle"
    turned: int = 0
    adjusted: int = 0
    lost: int = 0
    readings: list = field(default_factory=list)
    result: str = ""

    @property
    def active(self) -> bool:
        return self.state in ("turn", "adjust")

    def start(self) -> None:
        self.state, self.turned, self.adjusted, self.lost, self.readings = "turn", 0, 0, 0, []

    def _finish(self, result: str) -> None:
        self.state, self.result = "done", result

    def step(self, goal_rel, goal_vis: float) -> int | None:
        """goal_rel [2] robot frame of goal A, goal_vis its probability -> action, or None when the check is over."""
        seen = goal_vis > 0.5
        bearing = math.degrees(math.atan2(goal_rel[1], goal_rel[0])) if seen else 0.0
        if self.state == "turn":
            if seen and abs(bearing) <= self.ahead_deg:
                self.state, self.readings, self.lost = "adjust", [], 0
            elif self.turned >= self.max_turn:
                self._finish("goal_not_found")
                return None
            else:
                self.turned += 1
                return self.turn_action
        if self.state != "adjust":
            return None
        if not seen:
            self.lost += 1
            if self.lost > 3:                        # lost it: look for it again (counts against the turn budget)
                self.state = "turn"
                if self.turned >= self.max_turn:
                    self._finish("goal_lost")
                    return None
                self.turned += 1
                return self.turn_action
            return 0                                 # STOP: a missed frame or two, look again
        self.lost = 0
        if abs(bearing) > self.ahead_deg + 10.0:     # drifted off: re-centre first
            self.readings = []
            return ACTION_TURN_LEFT if bearing > 0 else ACTION_TURN_RIGHT
        self.readings = (self.readings + [math.hypot(goal_rel[0], goal_rel[1])])[-self.window:]
        if len(self.readings) < min(self.window, 2):
            return 0                                 # STOP: one more look before moving
        d = sorted(self.readings)[len(self.readings) // 2]
        err = d - self.target
        if abs(err) <= self.tol:
            self._finish(f"ok d={d:.2f}")
            return None
        if self.adjusted >= self.max_adjust:
            self._finish(f"budget d={d:.2f}")
            return None
        self.adjusted += 1
        self.readings = []                           # the robot moves: earlier readings are stale
        return ACTION_FORWARD if err > 0 else ACTION_BACKWARD
