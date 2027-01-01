"""frame_objects_v1: what one picture says about the things on the table, known or not (ProveNet wiki/20 14.2).

16 slots without a fixed order: the place of a slot says nothing about which thing is in it. Frame of the robot as everywhere
else (centre of the body, x ahead, y left, metres). The four cans are in the slots like everything else.

    obj     how sure it is that something is there, 0 to 1
    dx, dy  middle of the thing on the table
    radius  of the circle around it on the table
    z [16]  what it looks like, length 1: the same thing gives similar vectors from picture to picture, compared by cosine
    valid   the slot holds something; all numbers of an empty slot are 0
    source  who says so, per slot (SOURCES)

So far only the simulator fills them (sim/frame_oracle.py). Nothing that steers the robot reads them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from robot.target_memory import CAM_X, in_view

VERSION = "frame_objects_v1"
N, D = 16, 16
SOURCES = ("none", "sim_oracle")
THING_Z = (0.0, 0.08)                   # height (m) a thing is taken to have


@dataclass
class FrameObjects:
    obj: np.ndarray = field(default_factory=lambda: np.zeros(N, np.float32))
    dx: np.ndarray = field(default_factory=lambda: np.zeros(N, np.float32))
    dy: np.ndarray = field(default_factory=lambda: np.zeros(N, np.float32))
    radius: np.ndarray = field(default_factory=lambda: np.zeros(N, np.float32))
    z: np.ndarray = field(default_factory=lambda: np.zeros((N, D), np.float32))
    valid: np.ndarray = field(default_factory=lambda: np.zeros(N, bool))
    source: tuple[str, ...] = ("none",) * N
    version: str = VERSION

    def check(self) -> "FrameObjects":
        """ValueError if it breaks the contract."""
        v = self.valid
        if self.version != VERSION:
            raise ValueError(f"version {self.version!r}, not {VERSION!r}")
        if v.shape != (N,) or v.dtype != bool or len(self.source) != N or any(s not in SOURCES for s in self.source):
            raise ValueError("valid or source")
        for name, shape in (("obj", (N,)), ("dx", (N,)), ("dy", (N,)), ("radius", (N,)), ("z", (N, D))):
            a = getattr(self, name)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"{name}: shape {a.shape} instead of {shape}, or not finite")
            if a[~v].any():
                raise ValueError(f"{name}: an empty slot is not 0")
        if any((s != "none") != bool(k) for s, k in zip(self.source, v)):
            raise ValueError("source: exactly the filled slots have one")
        if (self.obj[v] <= 0).any() or (self.obj[v] > 1).any() or (self.radius[v] <= 0).any():
            raise ValueError("obj or radius out of range")
        if not np.allclose(np.linalg.norm(self.z[v], axis=1), 1.0, atol=1e-3):
            raise ValueError("z: length is not 1")
        return self

    def to_dict(self) -> dict:
        """For JSON; only the filled slots."""
        return dict(version=self.version, slots=[
            dict(slot=int(i), source=self.source[i], obj=float(self.obj[i]), dx=float(self.dx[i]), dy=float(self.dy[i]),
                 radius=float(self.radius[i]), z=[float(x) for x in self.z[i]]) for i in np.flatnonzero(self.valid)])

    @classmethod
    def from_dict(cls, d: dict) -> "FrameObjects":
        f, source = cls(version=d["version"]), ["none"] * N
        for s in d["slots"]:
            i = s["slot"]
            f.obj[i], f.dx[i], f.dy[i], f.radius[i], f.z[i], f.valid[i] = s["obj"], s["dx"], s["dy"], s["radius"], s["z"], True
            source[i] = s["source"]
        f.source = tuple(source)
        return f.check()


def seen_from(rel: np.ndarray, radius: np.ndarray, pan: float, tilt: float, margin_deg: float = 0.0) -> np.ndarray:
    """[n] bool: middle of a thing (robot frame) in the picture and not behind a nearer one."""
    rel, radius = np.asarray(rel, float).reshape(-1, 2), np.asarray(radius, float)
    out = np.array([in_view(p, pan, tilt, *THING_Z, margin_deg=margin_deg) for p in rel], bool)
    r, b = np.hypot(rel[:, 0] - CAM_X, rel[:, 1]), np.arctan2(rel[:, 1], rel[:, 0] - CAM_X)
    for k in np.flatnonzero(out):
        for j in range(len(rel)):
            if j != k and r[j] < r[k] and abs(math.remainder(b[j] - b[k], math.tau)) < math.atan2(radius[j], r[j]):
                out[k] = False
    return out
