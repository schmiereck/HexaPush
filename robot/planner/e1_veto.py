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

from .contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, MAUL_NONE, STOP, TURN_LEFT, TURN_RIGHT, CaptureState,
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
    sweep_front_m: float = 0.22
    pusher_x: float = 0.10
    pusher_y: float = 0.06
    free_x: float = 0.24        # a turn with a can straight ahead (x < free_x, |y| < free_y) swings the pusher wires
    free_y: float = 0.08        # through it: step back first (HomeOverhead 'free'; sim home_own: own can swept on turns)
    back_x: float = 0.06        # a locked can closer than FRONT + back_x ahead: step back; farther: turn away from it
    stall_n: int = 6            # leaky veto score threshold (catches both consecutive vetoes and 2-step ping-pong)
    escape_n: int = 2           # turns away from the nearest locked can before stepping clear (SPEC 7.4.3 escape)
    e0_stall: int = 3           # this many walking proposals in a row turned into STOP by E0 (wall_near) ...
    max_can_age: int = 60       # cans unseen for longer than this are too stale for hard near-field vetoes (live vo1)


class Veto:
    def __init__(self, params: VetoParams | None = None):
        self.p = params or VetoParams()
        self.fired = {"leg": 0, "corridor": 0, "sweep": 0, "escape": 0}
        self.in_row = 0
        self.e0_row = 0
        self._e0_since = 99
        self._e0_flip = False
        self.escape: list[int] = []
        self._sg = None

    def executed(self, proposed: int, done: int) -> None:
        """What E0 let through. ... then leave the spot: back off, turn away from the blocked subgoal, walk clear;
        if E0 blocks again soon after, flip turn side so a drifted pose cannot bounce off a rail repeatedly."""
        self._e0_since += 1
        if proposed in (FORWARD, ARC_LEFT, ARC_RIGHT) and done == STOP and not self.escape:
            self.e0_row += 1
        else:
            self.e0_row = 0
        if self.e0_row >= self.p.e0_stall and self._sg is not None:
            self.e0_row = 0
            if self._e0_since <= 15:
                self._e0_flip = not self._e0_flip
            else:
                self._e0_flip = False
            self._e0_since = 0
            gx, gy = self._sg.subgoal_body_xy
            turn = TURN_RIGHT if math.atan2(gy, gx) > 0 else TURN_LEFT
            if self._e0_flip:
                turn = TURN_LEFT if turn == TURN_RIGHT else TURN_RIGHT
            self.escape = [BACKWARD, turn, turn, FORWARD, FORWARD]
            self.fired["escape"] += 1

    def filter(self, a: int, sg: Subgoal, st: E3aState, cs: CaptureState) -> tuple[int, str | None]:
        self._sg = sg
        if self.escape and not sg.hold_stop:
            b, why = self._filter(self.escape.pop(0), sg, st, cs)
            return b, why or "escape"
        b, why = self._filter(a, sg, st, cs)
        # Leaky counter (+2 on veto, -1 on pass) catches both 6 consecutive vetoes and 2-step VETO<->OK ping-pong.
        self.in_row = self.in_row + 2 if why is not None else max(0, self.in_row - 1)
        if self.in_row >= self.p.stall_n * 2:
            self.in_row = 0
            rel = st.cans_body()
            age = np.asarray(st.can_age_steps)
            ks = [k for k in range(4) if st.can_known[k] and age[k] <= self.p.max_can_age and k != sg.maul_freigabe]
            if ks:
                k = min(ks, key=lambda k: math.hypot(*rel[k]))
                turn = TURN_RIGHT if rel[k][1] > 0 else TURN_LEFT
                self.escape = [turn] * self.p.escape_n + [FORWARD, FORWARD]
                self.fired["escape"] += 1
        return b, why

    def _filter(self, a: int, sg: Subgoal, st: E3aState, cs: CaptureState) -> tuple[int, str | None]:
        p = self.p
        rel = st.cans_body()
        age = np.asarray(st.can_age_steps)
        known = np.asarray(st.can_known, bool) & (age <= p.max_can_age)
        released = sg.maul_freigabe

        def carried(k):
            if k != released:
                return False
            if cs.pixel_target_in_pusher:
                return True
            x, y = rel[k]
            return FRONT - 0.02 < x < FRONT + p.pusher_x and abs(y) < p.pusher_y

        if a in (FORWARD, ARC_LEFT, ARC_RIGHT):
            rel_ok = (released != MAUL_NONE and bool(known[released])
                      and FRONT - 0.02 < rel[released][0] < 0.30 and abs(rel[released][1]) < 0.07)
            for k in range(4):
                if not known[k] or carried(k):
                    continue
                x, y = rel[k]
                # Tight-pair final capture (live vh6 L4): if target `released` is dead ahead inside 0.30 m and locked
                # can k sits beside/behind it (<0.18 m from target, >=9.5 cm laterally, not in front of target), allow
                # sliding into the target instead of bouncing forever in leg <-> sweep <-> escape.
                leg_y1_eff = p.leg_y1
                if (k != released and rel_ok and abs(y) >= 0.095
                        and x >= rel[released][0] - 0.04
                        and math.hypot(x - rel[released][0], y - rel[released][1]) < 0.18):
                    leg_y1_eff = 0.095
                if FRONT < x < FRONT + p.leg_x and p.leg_y0 <= abs(y) < leg_y1_eff:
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
                    if x > FRONT + p.back_x and not cs.pixel_any_in_pusher:
                        return (TURN_RIGHT if y > 0 else TURN_LEFT), "corridor"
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
                # Turning towards the released target can right in front of the funnel centers it (matches leg veto)
                if k == released and x > FRONT - 0.02 and abs(y) < p.leg_y1 and sgn * y >= 0:
                    continue
                r = math.hypot(x, y)
                if (r < p.sweep_m or (x > -0.02 and sgn * y > 0 and r < p.sweep_front_m)
                        or (k != released and 0.0 < x < p.free_x and abs(y) < p.free_y)):
                    near.append((r, x))
            if near:
                self.fired["sweep"] += 1
                if min(near)[1] > 0:
                    return BACKWARD, "sweep"
                # Stepping FORWARD away from a rear can must itself be clear of front cans
                front_blocked = (released == MAUL_NONE and cs.pixel_any_in_pusher)
                if not front_blocked:
                    for k in range(4):
                        if not known[k] or carried(k):
                            continue
                        x, y = rel[k]
                        if (FRONT < x < FRONT + p.leg_x and p.leg_y0 <= abs(y) < p.leg_y1) or (
                                k != released and FRONT < x < FRONT + p.corr_x and abs(y) < p.corr_y):
                            front_blocked = True
                            break
                return (STOP if front_blocked else FORWARD), "sweep"
        return a, None
