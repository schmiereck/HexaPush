"""Open map: every thing on the table, known or not, from frame_objects_v1 (ProveNet wiki/20 14.2).

Runs beside the map of the four cans (GyroPose) and only takes the pose from there. Nets, CommandStack and /status do not read it."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot.planner.frame_objects import FrameObjects, seen_from

GATE_M, GATE_FAR = 0.06, 0.14     # a thing is looked for this far from where it was: a pushed can moves 3 to 4 cm per step, and the far
GATE_MIN_M = 0.10                 # ones jump, two sightings of a can 70 cm away lay 13 cm apart. Set for the assumed OracleError.some()
COS_MIN = 0.7                # and has to look like it
SURE_HITS = 2                # seen this often: it is there
LOST_MISSES = 5              # not seen this often although it should be in the picture: it is gone
EDGE_DEG = 4.0               # so far inside the picture a thing has to be to be missed
KEEP = 0.5                   # share of the old values in the new ones


@dataclass
class Thing:
    id: int
    xy: np.ndarray           # on the table (m)
    radius: float
    z: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 0             # steps since it was seen

    @property
    def sure(self) -> bool:
        return self.hits >= SURE_HITS


class OpenMap:
    def __init__(self):
        self.all: list[Thing] = []
        self._next = 0

    def things(self) -> list[Thing]:
        return [t for t in self.all if t.sure]

    def circles(self) -> tuple[tuple[float, float, float], ...]:
        """For map_view.MapSnapshot.extra_objects."""
        return tuple((float(t.xy[0]), float(t.xy[1]), float(t.radius)) for t in self.things())

    def update(self, frame: FrameObjects, pose, pan: float, tilt: float) -> None:
        """pose (x, y, yaw) of the robot, and where its head really looks (deg). Without a pose: pose = None, nothing is put down."""
        for t in self.all:
            t.age += 1
        if pose is None:
            return
        frame.check()
        x, y, yaw = (float(v) for v in pose)
        c, s = math.cos(yaw), math.sin(yaw)
        slots = np.flatnonzero(frame.valid)
        at = np.array([(x + c * frame.dx[i] - s * frame.dy[i], y + s * frame.dx[i] + c * frame.dy[i]) for i in slots]).reshape(-1, 2)
        pairs = []
        for n, i in enumerate(slots):
            gate = max(GATE_MIN_M, GATE_M + GATE_FAR * math.hypot(frame.dx[i], frame.dy[i]))
            for k, t in enumerate(self.all):
                d, cos = math.hypot(*(at[n] - t.xy)), float(frame.z[i] @ t.z)
                if d < gate and cos > COS_MIN:
                    pairs.append((d / gate + (1 - cos), n, k))
        slot_of, used = {}, set()
        for _, n, k in sorted(pairs):
            if n not in used and k not in slot_of:
                slot_of[k] = n
                used.add(n)
        for k, n in slot_of.items():
            t, i = self.all[k], slots[n]
            t.xy, t.radius = KEEP * t.xy + (1 - KEEP) * at[n], KEEP * t.radius + (1 - KEEP) * float(frame.radius[i])
            z = KEEP * t.z + (1 - KEEP) * frame.z[i]
            t.z, t.hits, t.misses, t.age = z / np.linalg.norm(z), t.hits + 1, 0, 0
        if self.all:
            d = np.array([t.xy for t in self.all]) - (x, y)
            rel = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)
            expected = seen_from(rel, np.array([t.radius for t in self.all]), pan, tilt, EDGE_DEG)
            for k, t in enumerate(self.all):
                t.misses += k not in slot_of and bool(expected[k])
            self.all = [t for t in self.all if t.misses < (LOST_MISSES if t.sure else 2)]
        for n, i in enumerate(slots):
            if n not in used:
                self.all.append(Thing(self._next, at[n].copy(), float(frame.radius[i]), frame.z[i].astype(float).copy()))
                self._next += 1
