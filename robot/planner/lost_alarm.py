"""Does the robot still know where it is? From its own data only, no extra pictures.

Its pose says that a goal must be in the picture, straight ahead and at a distance where the encoder normally recognises
it, but it is not there. Three such pictures without a fitting sighting in between raise the alarm.

68 stored live runs against the overhead camera (2026-12-23, ProveNet wiki/20): 86..93 % of the alarms were right, about
half of the stretches with a wrong pose were noticed, after a median of 14..18 steps. A silent alarm proves nothing.
In the pixel sim it is often wrong while a can is carried, because the encoder misses far goals then: only 25 of 44 times
the pose was off by more than 20 cm or 25 deg.
Live it is the same since the pose comes from the gyro: 87 runs replayed, 1 of 10 alarms while carrying was right, 6 of 7
without a can (2026-12-25). So while carrying it takes more missing sightings: 7 of 10 alarms right instead
of 7 of 17.
"""

from __future__ import annotations

import math

from .contracts import wrap
from .orient import GOALS, VIS_MIN

MISSES = 3
MISSES_CARRYING = 6             # a can in the pusher hides far goals
AHEAD, NEAR_M, FAR_M = math.radians(15.0), 0.35, 1.2        # here a goal must be recognised
FITS = math.radians(25.0)                                   # a sighting this close to the expected bearing confirms the pose
PAN_MAX_DEG = 7.5
PAUSE = 20                                                  # frames of trust in a pose that was just measured or given


class LostAlarm:
    def __init__(self):
        self.misses = self.pause = 0

    def reset(self) -> None:
        """The pose was just measured anew or came from outside."""
        self.misses, self.pause = 0, PAUSE

    def add(self, pose, pos, vis, pan: float, carrying: bool = False) -> bool:
        """One frame. True: the robot is probably not where it thinks it is."""
        if self.pause > 0:
            self.pause -= 1
            return False
        if pos is None or vis is None or abs(float(pan)) >= PAN_MAX_DEG:
            return False
        miss = fit = False
        for g, (gx, gy) in enumerate(GOALS):
            r = math.hypot(gx - pose[0], gy - pose[1])
            b = wrap(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
            if vis[4 + g] > VIS_MIN:
                fit |= abs(wrap(math.atan2(pos[4 + g][1], pos[4 + g][0]) - b)) < FITS
            else:
                miss |= NEAR_M < r < FAR_M and abs(b) < AHEAD
        self.misses = 0 if fit else self.misses + miss
        if self.misses < (MISSES_CARRYING if carrying else MISSES):
            return False
        self.misses = 0
        return True


__all__ = ["LostAlarm", "PAUSE"]
