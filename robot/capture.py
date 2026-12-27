"""One place for "target can in the pusher", used by live_fsm (--full-stack) and bench/sim_obstacle (--real-capture).

Per step: capture_vote (pixel bit or learned head, color gate), then 3 of the last 8 steps while searching / grabbing.
While pushing the vote of the single step counts; while releasing and homing it is always False.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PUSH = ("push_goal", "push_point")
OFF = ("release", "reback", "home", "home_face", "done")


@dataclass
class CaptureParams:
    window: int = 8
    votes: int = 3
    pixel_gate: float | None = None
    gate_colors: tuple[int, ...] = (0, 1, 2, 3)
    head_needs_pixel: bool = False
    head_votes: int = 0
    pixel_strong: int = 0
    pixel_strong_maxdist: int = -1


class CaptureVote:
    def __init__(self, params: CaptureParams):
        self.p = params
        self.clear()

    def clear(self) -> None:
        self.cip: list[bool] = []
        self.px: list[bool] = []        # pixel bit without the gate
        self.dist: list[int] = []       # distance field of the code (bits 4-5)
        self.head: list[bool] = []      # learned head alone

    def step(self, pixel: bool, learned_p, tc: int, thr: float | None, code: int, expert, tag: str) -> bool:
        """expert: the running expert (phase, _reback_left); tag: phase tag of the last subgoal."""
        from robot.live_fsm import capture_vote, head_votes_fire, pixel_strong_fires
        p, gate = self.p, tc in self.p.gate_colors
        cip, _ = capture_vote(pixel, learned_p, tc, 1.0 if thr is None else thr, p.pixel_gate if gate else None,
                              head_needs_pixel=p.head_needs_pixel and gate)
        if expert.phase in PUSH:
            self.clear()
            return bool(cip)
        if expert.phase in OFF or tag in ("release", "reback") or getattr(expert, "_reback_left", 0) > 0:
            self.clear()
            return False
        n = p.window
        self.cip = (self.cip + [bool(cip)])[-n:]
        self.px = (self.px + [bool(pixel)])[-n:]
        self.dist = (self.dist + [(int(code) >> 4) & 3])[-n:]
        self.head = (self.head + [bool(learned_p is not None and thr is not None and float(learned_p[tc]) >= thr)])[-n:]
        return (sum(self.cip) >= p.votes
                or (gate and pixel_strong_fires(self.px, self.dist, p.pixel_strong, p.pixel_strong_maxdist))
                or head_votes_fire(self.head, p.head_votes))
