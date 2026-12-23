"""Where am I? One turn on the spot, then position and heading from everything the camera said about the two goals.

A single goal sighting is not enough: the boards look alike and position and heading can be traded against each other.
Over a whole turn both boards are seen from the same place, and only one place fits all sightings. The fit cuts off large
errors, so sightings that name the wrong board drop out. `margin` says how much worse the best different place fits; if it
is small the honest answer is "I do not know".

Thresholds chosen on 96 turns in the pixel sim (seeds 21, 22), see ProveNet wiki/20.
"""

from __future__ import annotations

import math

import numpy as np

from robot.language.geometry import CAN_R, TABLE_X, TABLE_Y

GOALS = np.array([[-0.75, 0.0], [0.75, 0.0]])
VIS_MIN = 0.5
BEARING_SD, CUT = math.radians(6.0), 12.0           # one sighting; its cost is limited to CUT
RATE_SD = 0.09                                      # real turn / commanded turn
FIRST, LAST = 14, 30                                # frames: first try, final answer
SURE, ENOUGH = 20.0, 8.0                            # margin to stop early / to answer at the end
SIGMA = (0.08, 0.08, math.radians(12.0))            # typical error of an answer, m m rad


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Turn:
    def __init__(self):
        self.goal: list[tuple] = []                 # turned so far (rad), goal, bearing, distance
        self.can: list[tuple] = []                  # turned so far (rad), can, x, y in the robot frame
        self.frames = 0
        self.turned = 0.0
        self.margin = 0.0
        self.pose: np.ndarray | None = None
        self.rate = 1.0

    def add(self, pos, vis, pan: float, turned_rad: float) -> None:
        """One frame; turned_rad: commanded turn since the last one."""
        self.turned += turned_rad
        if pos is None or abs(float(pan)) > 1.0:
            return
        self.frames += 1
        for g in (0, 1):
            if vis[4 + g] > VIS_MIN:
                x, y = pos[4 + g]
                self.goal.append((self.turned, g, math.atan2(y, x), math.hypot(x, y)))
        self.can += [(self.turned, k, *pos[k]) for k in range(4) if vis[k] > VIS_MIN and math.hypot(*pos[k]) < 1.3]

    def solve(self, last: bool = False) -> bool:
        """True: self.pose is the answer. last: no more frames will come, a smaller margin is enough."""
        if len(self.goal) < 2 or not (last or self.frames >= FIRST):
            return False
        t, g, b, r = np.array(self.goal).T
        t, at, sd_r = t - self.turned, GOALS[g.astype(int)], 0.03 + 0.08 * r

        def cost(p):                                # p: x, y, heading now, turn rate
            d = at[None] - p[:, None, :2]
            eb = _wrap(np.arctan2(d[..., 1], d[..., 0]) - p[:, 2:3] - t * p[:, 3:4] - b) / BEARING_SD
            er = (np.hypot(d[..., 0], d[..., 1]) - r) / sd_r
            return np.minimum(eb ** 2 + er ** 2, CUT).sum(1) + ((p[:, 3] - 1.0) / RATE_SD) ** 2

        grid = np.stack(np.meshgrid(np.linspace(-0.63, 0.63, 15), np.linspace(-0.28, 0.28, 8),
                                    np.arange(24) * math.tau / 24, (0.93, 1.0, 1.07), indexing="ij"), -1).reshape(-1, 4)
        c_grid = cost(grid)
        best, rng = grid[np.argsort(c_grid)[:200]], np.random.default_rng(0)
        for i in range(14):                         # shrinking random search: robust to the cut-off, no gradients
            new = (best[None] + rng.normal(size=(8, *best.shape)) * np.array([.05, .05, .15, .07]) * 0.75 ** i).reshape(-1, 4)
            new = np.concatenate([best, new])
            new[:, 0], new[:, 1] = new[:, 0].clip(-0.68, 0.68), new[:, 1].clip(-0.34, 0.34)
            c = cost(new)
            o = np.argsort(c)[:200]
            best, c_best = new[o], float(c[o[0]])
        p = best[0]
        other = (np.hypot(grid[:, 0] - p[0], grid[:, 1] - p[1]) > 0.25) | (abs(_wrap(grid[:, 2] - p[2])) > math.radians(40))
        self.margin = float(c_grid[other].min() - c_best)
        if self.margin <= (ENOUGH if last else SURE):
            return False
        self.pose, self.rate = np.array([p[0], p[1], _wrap(p[2])]), float(p[3])
        return True

    def cans(self) -> dict[int, tuple[float, float]]:
        """Cans seen at least twice at the same place during the turn. The one that turns with the robot is not."""
        out = {}
        for k in range(4):
            s = np.array([(t, x, y) for t, j, x, y in self.can if j == k])
            if len(s) < 2:
                continue
            h = self.pose[2] + (s[:, 0] - self.turned) * self.rate
            w = self.pose[:2] + np.stack([np.cos(h) * s[:, 1] - np.sin(h) * s[:, 2],
                                          np.sin(h) * s[:, 1] + np.cos(h) * s[:, 2]], -1)
            m = np.median(w, 0)
            if (np.hypot(*(w - m).T) < 0.12).sum() >= max(2, len(w) / 2) and abs(m[0]) < TABLE_X + CAN_R and abs(m[1]) < TABLE_Y + CAN_R:
                out[k] = (float(m[0]), float(m[1]))
        return out


__all__ = ["Turn", "LAST", "SIGMA"]
