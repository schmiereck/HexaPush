"""Goal plausibility guard for the home phase (user 2026-12-12, after live d09 run 7).

In d09 the robot stood 0.2 m in front of the task goal near the corner; the goal centre lay 45-80 deg to the side,
outside the view, yet the encoder (v16b, and v16a / v16d on replay) reported "goal straight ahead at 0.8-0.9 m",
probably the rail in front of it. The home FSM kept walking forward against the rail (the overhead camera shows the
robot no longer moving) and ended 66 cm off. Goals that really are in view are read well even when near (v16a dist_cls
median 0.32 m for goals under 0.35 m).

The guard asks that a goal seen ahead comes nearer while the robot walks towards it: per goal it keeps the median of
the first `n_med` readings ahead as an anchor and adds up the forward distance of the executed actions (live gait,
target_memory.MOTION_LIVE). Once `min_walk` has been walked, the median of the latest readings must be at least
`min_ratio` x walked nearer than the anchor; otherwise the goal is reported as not visible for `block_steps` frames, so
the home FSM searches (turns) instead of walking on. Otherwise the latest median becomes the new anchor. A goal that
leaves the ahead cone or is unseen for more than `max_gap` frames starts afresh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from robot.target_memory import MOTION_LIVE

LOCOMOTION = range(1, 9)


@dataclass
class _Track:
    anchor: float | None = None
    readings: list = field(default_factory=list)
    walked: float = 0.0
    gap: int = 0
    blocked: int = 0

    def reset(self) -> None:
        self.anchor, self.readings, self.walked, self.gap = None, [], 0.0, 0


@dataclass
class GoalGuard:
    ahead_deg: float = 35.0
    n_med: int = 3
    min_walk: float = 0.27     # nine gait cycles straight ahead (far readings are noisy, +-0.1 m)
    min_ratio: float = 0.30    # the reading must shrink by at least this share of the walked distance
    max_gap: int = 3
    block_steps: int = 6
    tracks: dict = field(default_factory=lambda: {4: _Track(), 5: _Track()})
    blocks: int = 0

    def filter(self, pos, vis) -> np.ndarray:
        """Percept of this frame -> visibility [6] with implausible goal readings set to 0."""
        vis = np.asarray(vis, float).copy()
        for g, t in self.tracks.items():
            if t.blocked > 0:
                t.blocked -= 1
                vis[g] = 0.0
                continue
            if vis[g] <= 0.5:
                t.gap += 1
                if t.gap > self.max_gap:
                    t.reset()
                continue
            p = np.asarray(pos[g], float)
            if abs(math.degrees(math.atan2(p[1], p[0]))) > self.ahead_deg:
                t.reset()
                continue
            t.gap = 0
            t.readings = (t.readings + [float(np.hypot(*p))])[-self.n_med:]
            if len(t.readings) < self.n_med:
                continue
            med = float(np.median(t.readings))
            if t.anchor is None:
                t.anchor, t.walked = med, 0.0
                continue
            if t.walked >= self.min_walk:
                if t.anchor - med < self.min_ratio * t.walked:
                    t.reset()
                    t.blocked = self.block_steps
                    self.blocks += 1
                    vis[g] = 0.0
                    continue
                t.anchor, t.walked = med, 0.0
        return vis

    def move(self, action: int, cycles: float) -> None:
        """Add the forward distance of the executed action to every goal being tracked."""
        if int(action) not in LOCOMOTION or cycles <= 0:
            return
        fwd = MOTION_LIVE.get(int(action), (0.0, 0.0, 0.0))[0] * float(cycles)
        for t in self.tracks.values():
            if t.anchor is not None:
                t.walked = max(0.0, t.walked + fwd)
