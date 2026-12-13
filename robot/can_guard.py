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
               a can home; the next frames turn away via 'ahead'. Live d20 the bit fired on the bright bare table
               (10 of 96 fires true), so by default it only counts when the encoder also sees a can right in front
               of the pusher (x - FRONT < pusher_m, |y| < half_w)
    side       turning on the spot towards a can close beside the body (x - FRONT < side_m, half_w <= |y| < side_w,
               on the turn side) sweeps it with wing and legs (live d20 run 1, blue 12 cm ahead / 12-15 cm left,
               TURN_LEFT shoved it 7 cm): BACKWARD first, the FSM turns once the can is behind the wing
    memory     a can close to the body soon leaves the camera's field of view (live d21 run 6: red 12 cm ahead,
               14 cm right, unseen, TURN_RIGHT swept it 10 cm). observe()/move() keep the last seen robot-frame
               position of each can, shifted by the robot's own motion (target_memory.ego_motion), while it is out of
               view; a remembered can that should be in view but is not seen is dropped, as is one older than
               mem_steps or farther than mem_range_m. The rules use seen and remembered cans alike.
    detour     live 2026-12-13 (cans anywhere on the table, not only in the corners): between the robot and goal A
               'ahead' turned the robot away, the FSM turned it straight back to the goal, 58 fires in one run, the
               robot never got past. Now 'ahead' starts a detour that ignores the FSM until it is over: turn on the
               spot away from the can (one fixed direction) until the corridor is clear by clear_w, then walk
               FORWARD until the can is beside the body's rear half (x - FRONT < pass_dx, from the memory), then
               hand back. A new can in the corridor while passing restarts the turn.
    give up    live 2026-12-13 (a broken leg servo made BACKWARD walk forward): 'pusher' fired 67 times in a row and
               shoved two cans into the rail. After pusher_max pusher fires in a row, or give_n interventions within
               the last give_window steps, the guard stops the robot for the rest of the home phase (reason 'stuck').
    look       head moves (LOOK_*) and STOP never move the body and are never replaced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot.target_memory import FRONT, OBJ_Z, ego_motion, in_view
from sim.safety_detector import (ACTION_ARC_LEFT, ACTION_ARC_RIGHT, ACTION_BACKWARD, ACTION_FORWARD, ACTION_STOP,
                                 ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT, ACTION_TURN_LEFT, ACTION_TURN_RIGHT)

ADVANCING = (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)
BODY_MOVES = (ACTION_FORWARD, ACTION_BACKWARD, ACTION_TURN_LEFT, ACTION_TURN_RIGHT, ACTION_ARC_LEFT, ACTION_ARC_RIGHT,
              ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT)


@dataclass
class CanGuardParams:
    ahead_m: float = 0.25      # corridor length in front of the body edge
    half_w: float = 0.10       # corridor half width: pusher half width 6 cm + can radius 3.3 cm + margin
    vis_min: float = 0.5
    back_on_pixel: bool = True
    pixel_needs_net: bool = True   # pixel bit counts only with an encoder can right in front of the pusher
    pusher_m: float = 0.10
    side_m: float = 0.12
    side_w: float = 0.22
    memory: bool = True
    mem_steps: int = 15          # forget a remembered can after this many steps out of view
    mem_range_m: float = 0.45    # only the near field matters
    detour: bool = True
    clear_w: float = 0.14        # detour turn ends when no can is in the corridor this wide (half width)
    max_turn: int = 7            # 7 x 14.9 deg ~ 105 deg
    pass_dx: float = -0.15       # the can is passed once it is this far behind the body edge (beside the rear legs)
    max_pass: int = 14           # ~3 cm per FORWARD step
    pusher_max: int = 6
    give_window: int = 30
    give_n: int = 24


class CanGuard:
    def __init__(self, params: CanGuardParams | None = None):
        self.p = params or CanGuardParams()
        self.fired_ahead = 0
        self.fired_pusher = 0
        self.fired_side = 0
        self.mem_pos: dict[int, np.ndarray] = {}
        self.mem_age: dict[int, int] = {}
        self.fired_detour = 0
        self.mode: str | None = None     # None / "turn" / "pass" / "stuck"
        self.det_k: int | None = None
        self.det_turn = ACTION_TURN_LEFT
        self.det_n = 0
        self.pusher_run = 0
        self.recent: list[bool] = []

    def observe(self, pos, vis, pan: float, tilt: float) -> None:
        """Update the near-field can memory from one percept (call once per step, before filter)."""
        if not self.p.memory or pos is None or vis is None:
            return
        pos, vis = np.asarray(pos, float), np.asarray(vis, float)
        for k in range(4):
            if vis[k] > self.p.vis_min:
                self.mem_pos[k], self.mem_age[k] = pos[k].copy(), 0
            elif k in self.mem_pos and in_view(self.mem_pos[k], pan, tilt, *OBJ_Z[k], margin_deg=3.0):
                del self.mem_pos[k], self.mem_age[k]          # should be seen but is not: gone or wrong

    def move(self, action: int, cycles: float = 1.0) -> None:
        """Shift the remembered cans by the robot's own motion for the executed action."""
        for k in list(self.mem_pos):
            self.mem_pos[k] = ego_motion(self.mem_pos[k][None], action, cycles)[0]
            self.mem_age[k] += 1
            if self.mem_age[k] > self.p.mem_steps or float(np.hypot(*self.mem_pos[k])) > self.p.mem_range_m:
                del self.mem_pos[k], self.mem_age[k]

    def _seen(self, pos, vis) -> dict[int, tuple[float, float]]:
        """Seen and remembered cans as {k: (x - FRONT, y)}; a fresh sighting wins over the memory."""
        out = {}
        if pos is not None and vis is not None:
            pos, vis = np.asarray(pos, float), np.asarray(vis, float)
            out = {k: (float(pos[k][0]) - FRONT, float(pos[k][1])) for k in range(4) if vis[k] > self.p.vis_min}
        if self.p.memory:
            for k, m in self.mem_pos.items():
                out.setdefault(k, (float(m[0]) - FRONT, float(m[1])))
        return out

    def blocking_can(self, pos, vis) -> int | None:
        """Index of the nearest seen or remembered can in the corridor ahead, or None."""
        best, best_x = None, None
        for k, (dx, y) in sorted(self._seen(pos, vis).items()):
            if -0.02 < dx < self.p.ahead_m and abs(y) < self.p.half_w and (best_x is None or dx < best_x):
                best, best_x = k, dx
        return best

    def _in_corridor(self, seen, half_w: float) -> dict[int, tuple[float, float]]:
        return {k: v for k, v in seen.items() if -0.02 < v[0] < self.p.ahead_m and abs(v[1]) < half_w}

    def _detour(self, seen) -> int | None:
        """Next detour action, or None when the detour is over."""
        if self.mode == "turn":
            if not self._in_corridor(seen, self.p.clear_w) or self.det_n >= self.p.max_turn:
                self.mode, self.det_n = "pass", 0
            else:
                self.det_n += 1
                return self.det_turn
        if self.mode == "pass":
            can = seen.get(self.det_k) if self.det_k is not None else None
            if self.det_n >= self.p.max_pass or (can is not None and can[0] < self.p.pass_dx) or (
                    can is None and self.det_n >= 4):
                self.mode = None
                return None
            if self._in_corridor(seen, self.p.half_w):            # another can in the way: turn again
                self.mode, self.det_n = "turn", 1
                return self.det_turn
            self.det_n += 1
            return ACTION_FORWARD
        return None

    def filter(self, action: int, pos, vis, can_in_pusher_any: bool) -> tuple[int, str | None]:
        """Action to execute instead of the FSM's `action`, plus the reason ('pusher' / 'ahead' / 'side' / 'detour' /
        'stuck') or None."""
        if self.mode == "stuck":
            return ACTION_STOP, "stuck"
        act, why = self._filter(action, pos, vis, can_in_pusher_any)
        self.pusher_run = self.pusher_run + 1 if why == "pusher" else 0
        self.recent = (self.recent + [why is not None])[-self.p.give_window:]
        if self.pusher_run > self.p.pusher_max or sum(self.recent) >= self.p.give_n:
            self.mode = "stuck"
            return ACTION_STOP, "stuck"
        return act, why

    def _filter(self, action: int, pos, vis, can_in_pusher_any: bool) -> tuple[int, str | None]:
        seen = self._seen(pos, vis)
        moves = action in BODY_MOVES or self.mode is not None
        if self.p.back_on_pixel and can_in_pusher_any and moves and action != ACTION_BACKWARD and (
                not self.p.pixel_needs_net
                or any(dx < self.p.pusher_m and abs(y) < self.p.half_w for dx, y in seen.values())):
            self.fired_pusher += 1
            self.mode = None
            return ACTION_BACKWARD, "pusher"
        if self.mode is not None:
            a = self._detour(seen)
            if a is not None:
                self.fired_detour += 1
                return a, "detour"
        if action in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT):
            sign = 1.0 if action == ACTION_TURN_LEFT else -1.0      # +y = left
            if any(-0.05 < dx < self.p.side_m and self.p.half_w <= sign * y < self.p.side_w for dx, y in seen.values()):
                self.fired_side += 1
                return ACTION_BACKWARD, "side"
        if action in ADVANCING:
            k = self.blocking_can(pos, vis)
            if k is not None:
                self.fired_ahead += 1
                turn = ACTION_TURN_RIGHT if seen[k][1] >= 0.0 else ACTION_TURN_LEFT
                if self.p.detour:
                    self.mode, self.det_k, self.det_turn, self.det_n = "turn", k, turn, 1
                return turn, "ahead"
        return action, None
