"""E1: task-free near-field veto (SPEC v0.3 §7.4.2) between E2 and the E0 shield.

Checks the proposed action against the E3a can map in the body frame (known cans only) and the colour-free pixel bit:
    leg      FORWARD / ARC_* while a can stands in front of a front leg (FRONT < x < FRONT + leg_x, leg_y0 <= |y| < leg_y1):
             always, also for the released can. Instead: turn towards it when it is the released can (centres it in the
             funnel), else away from it.
    corridor FORWARD / ARC_* while a can that is not released (all four when maul_freigabe = -1) stands in the pusher
             corridor (|y| < corr_y, FRONT < x < FRONT + corr_x), or the pixel bit says something is in the pusher while
             nothing is released: BACKWARD.
    sweep    TURN_* with a can within sweep_m of the body centre, or within sweep_front_m on the side the pusher wires
             and front legs swing to (released can in the pusher excepted): step away first (BACKWARD if it is ahead,
             else FORWARD).
Returns (action, reason or None). A can in the pusher funnel (x < FRONT + pusher_x, |y| < pusher_y) is the carried
can: it is never an obstacle while it is the released one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, MAUL_NONE, TURN_LEFT, TURN_RIGHT, CaptureState,
                        E3aState, Subgoal)

FRONT = 0.085


@dataclass
class VetoParams:
    leg_x: float = 0.15
    leg_y0: float = 0.05
    leg_y1: float = 0.15
    corr_x: float = 0.10        # E1 horizon is 1-3 steps (~3 cm each): only a can this close ahead of the pusher
    corr_y: float = 0.07
    sweep_m: float = 0.17
    sweep_front_m: float = 0.24
    pusher_x: float = 0.10
    pusher_y: float = 0.06


class Veto:
    def __init__(self, params: VetoParams | None = None):
        self.p = params or VetoParams()
        self.fired = {"leg": 0, "corridor": 0, "sweep": 0}

    def filter(self, a: int, sg: Subgoal, st: E3aState, cs: CaptureState) -> tuple[int, str | None]:
        p = self.p
        rel = st.cans_body()
        known = np.asarray(st.can_known, bool)
        released = sg.maul_freigabe

        def carried(k):
            x, y = rel[k]
            return k == released and FRONT - 0.02 < x < FRONT + p.pusher_x and abs(y) < p.pusher_y

        if a in (FORWARD, ARC_LEFT, ARC_RIGHT):
            for k in range(4):
                if not known[k] or carried(k):
                    continue
                x, y = rel[k]
                if FRONT < x < FRONT + p.leg_x and p.leg_y0 <= abs(y) < p.leg_y1:
                    self.fired["leg"] += 1
                    toward = TURN_LEFT if y > 0 else TURN_RIGHT
                    away = TURN_RIGHT if y > 0 else TURN_LEFT
                    return (toward if k == released else away), "leg"
            for k in range(4):
                if not known[k] or k == released:
                    continue
                x, y = rel[k]
                if FRONT < x < FRONT + p.corr_x and abs(y) < p.corr_y:
                    self.fired["corridor"] += 1
                    return BACKWARD, "corridor"
            if released == MAUL_NONE and cs.pixel_any_in_pusher:
                self.fired["corridor"] += 1
                return BACKWARD, "corridor"
        if a in (TURN_LEFT, TURN_RIGHT):
            sgn = 1.0 if a == TURN_LEFT else -1.0
            near = []
            for k in range(4):
                if not known[k] or carried(k):
                    continue
                x, y = rel[k]
                r = math.hypot(x, y)
                if r < p.sweep_m or (x > -0.02 and sgn * y > 0 and r < p.sweep_front_m):
                    near.append((r, x))
            if near:
                self.fired["sweep"] += 1
                return (BACKWARD if min(near)[1] > 0 else FORWARD), "sweep"
        return a, None
