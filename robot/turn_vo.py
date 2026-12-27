"""COPY of NetResearch netresearch/hexa_vo.py (9b69fee), change it there. The hexapod's own turn from successive camera pictures: plain geometry, no net, no knowledge of the room (step 2a of
the roadmap agreed with antigravity 2026-12-26). Needs numpy and OpenCV; without OpenCV every step is `valid=False`.

    vo = TurnVO()
    r = vo.step(rgb, pan_deg, tilt_deg, prior_deg, applied_deg)   # once per control step; RGB, not BGR
    r.delta_yaw_deg, r.n_matches, r.valid                         # turn since the previous call, left positive
    vo.reset()                                                    # at the start of a run and after a gap in the pictures

pan_deg / tilt_deg: ACTUAL head angles (hexa_percept.pan_actual for commanded pan). prior_deg: what is believed about the
turn since the last call without the picture (gyro, or the table per action); used only where the picture says nothing,
never to choose between matches, so the picture stays an independent check of the gyro.

How: SIFT points of a small, evenly shrunk picture; every match with an older picture gives a change of azimuth in the
body frame; the densest 2 deg window of these changes is the turn. Things that ride along vote for 0, far things for the
turn. If the previous picture gives fewer than `min_matches` votes, the pictures before it are tried (`back`): their
answer also corrects the prior that had to be used in between. For that the block must know what the caller really used:
applied_deg = the turn the caller booked for the PREVIOUS call (e.g. the gyro's, where the gyro leads); leave it out if
that was delta_yaw_deg. A moved head (pan changed) gives valid=False, head_moved=True and the prior; what the picture
said stands in raw_yaw_deg only.
"""
import math
from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:                                          # the simulator's environment: degrade, do not fail
    cv2 = None

FOVY, PITCH = 41.0, -4.5


@dataclass
class Turn:
    delta_yaw_deg: float                                     # the picture's turn if valid, else the prior
    n_matches: int                                           # votes for it (0 = the picture says nothing)
    valid: bool                                              # enough votes and the head at rest
    head_moved: bool = False
    back: int = 1                                            # how many pictures ago the matched picture is
    raw_yaw_deg: float = math.nan                            # the picture's own turn, also when it is not trusted


def densest(d, half=1.0):
    """densest window of the azimuth changes -> (median inside it, votes)"""
    if len(d) == 0:
        return 0.0, 0
    n = (np.abs(d[:, None] - d[None]) <= half).sum(1)
    k = np.abs(d - d[n.argmax()]) <= half
    return float(np.median(d[k])), int(k.sum())


class TurnVO:
    def __init__(self, width=120, features=150, min_matches=8, back=3, ratio=0.75, max_climb_deg=6.0, contrast=0.015):
        self.w, self.min, self.back, self.ratio, self.climb = width, min_matches, back, ratio, max_climb_deg
        self.sift = cv2.SIFT_create(features, contrastThreshold=contrast) if cv2 is not None else None
        self.reset()

    def reset(self):
        self.old = []                                        # newest first: (azimuth, elevation, descriptors, pan, yaw)

    def _look(self, rgb, pan, tilt):
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        h = round(self.w * g.shape[0] / g.shape[1])
        if g.shape[1] != self.w:
            g = cv2.resize(g, (self.w, h), interpolation=cv2.INTER_AREA)
        k, d = self.sift.detectAndCompute(g, None)
        if d is None:
            return np.zeros(0), np.zeros(0), None
        uv, f = np.array([q.pt for q in k]), h / 2 / math.tan(math.radians(FOVY / 2))
        x, y, p = -(uv[:, 0] - (self.w - 1) / 2) / f, -(uv[:, 1] - (h - 1) / 2) / f, math.radians(PITCH + tilt)
        fwd, up = math.cos(p) - y * math.sin(p), math.sin(p) + y * math.cos(p)
        return np.degrees(np.arctan2(x, fwd)) + pan, np.degrees(np.arctan2(up, np.hypot(x, fwd))), d

    def _match(self, new, old):
        (az1, el1, d1), (az0, el0, d0) = new, old[:3]
        if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
            return 0.0, 0
        D = np.maximum((d0 ** 2).sum(1)[:, None] + (d1 ** 2).sum(1)[None] - 2 * d0 @ d1.T, 0)
        two = np.argpartition(D, 1, 1)[:, :2]
        v = np.take_along_axis(D, two, 1)
        j, best, second = two[np.arange(len(D)), v.argmin(1)], v.min(1), v.max(1)
        i = np.flatnonzero((best < self.ratio ** 2 * second) & (np.abs(el1[j] - el0) < self.climb))
        return densest(az0[i] - az1[j[i]])

    def step(self, rgb, pan_deg=0.0, tilt_deg=0.0, prior_deg=0.0, applied_deg=None):
        prior = float(prior_deg) if np.isfinite(prior_deg) else 0.0
        if self.sift is None:
            return Turn(prior, 0, False)
        new = self._look(rgb, float(pan_deg), float(tilt_deg))
        if not self.old:
            self.old = [(*new, float(pan_deg), 0.0)]
            return Turn(0.0, 0, False)
        if applied_deg is not None and len(self.old) > 1 and np.isfinite(applied_deg):
            self.old[0] = (*self.old[0][:4], self.old[1][4] + float(applied_deg))
        last, best = self.old[0], None
        for b, o in enumerate(self.old[:self.back], 1):
            d, n = self._match(new, o)
            moved = abs(o[3] - pan_deg) > 0.5
            if n >= self.min and not moved:
                best = Turn(o[4] + d - last[4], n, True, abs(last[3] - pan_deg) > 0.5, b, o[4] + d - last[4])
                break
            if b == 1:
                first = Turn(prior, n, False, moved, 1, d if n else math.nan)
        r = best or first
        self.old = [(*new, float(pan_deg), last[4] + r.delta_yaw_deg)] + self.old[:self.back - 1]
        return r
