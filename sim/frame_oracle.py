"""frame_objects_v1 from the truth of the simulator, with errors that can be set. There is no detector yet: every slot says "sim_oracle"."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot.planner.frame_objects import D, N, FrameObjects, seen_from
from sim.hexapush_sim import CAN_H, CAN_R, CAN_RGB, FOREIGN_KINDS, HexaPushSim


@dataclass(frozen=True)
class OracleError:
    bearing_deg: float = 0.0
    distance: float = 0.0        # relative
    radius: float = 0.0          # relative
    z: float = 0.0               # length of what is added to z
    miss_p: float = 0.0          # share of things in the picture that are not reported

    @classmethod
    def some(cls) -> "OracleError":
        """Assumed, not measured: about as good as the encoder is for a can in the picture."""
        return cls(bearing_deg=1.5, distance=0.08, radius=0.1, z=0.2, miss_p=0.1)


def look_vector(kind: str, rgb, radius: float, height: float) -> np.ndarray:
    """[16] of length 1 from kind, colour and size. Stands in for what a net would learn."""
    c, v = np.asarray(rgb, float), np.zeros(D)
    v[FOREIGN_KINDS.index(kind)] = 0.3
    v[3:6], v[6] = 2.0 * (c - c.mean()), c.mean() - 0.5
    v[7], v[8] = 10 * (radius - 0.04), 5 * (height - 0.08)
    return v / np.linalg.norm(v)


KNOWN_COS = 0.96             # looks like one of the four cans (at 0.9 every eighth unknown thing did)


def can_looks() -> np.ndarray:
    """[4, 16] how the four cans look."""
    return np.array([look_vector("can", c, CAN_R, CAN_H) for c in CAN_RGB])


class SimOracle:
    def __init__(self, sim: HexaPushSim, seed: int = 0, error: OracleError | None = None):
        self.sim, self.error = sim, error or OracleError()
        self.rng = np.random.default_rng([seed, 49979687])      # its own: the simulation runs the same with and without it

    def head(self) -> tuple[float, float]:
        """Where the head really looks (deg)."""
        pan, tilt = self.sim.gt()["gt_head_pan_tilt_deg"]
        return float(pan), float(tilt)

    def look(self) -> FrameObjects:
        e, rng = self.error, self.rng
        things = [dict(kind="can", xy=p[:2], radius=CAN_R, height=CAN_H, rgb=c) for p, c in zip(self.sim.cans_xyz(), CAN_RGB) if p[2] > -0.05]
        things += self.sim.foreign_things()
        out, source = FrameObjects(), ["none"] * N
        rel = self.sim.to_robot(np.array([t["xy"] for t in things]).reshape(-1, 2))
        slots = iter(rng.permutation(N))
        for t, p, there in zip(things, rel, seen_from(rel, [t["radius"] for t in things], *self.head())):
            if not there or rng.random() < e.miss_p:
                continue
            i = int(next(slots))
            r, b = math.hypot(*p) * math.exp(rng.normal(0, e.distance)), math.atan2(p[1], p[0]) + math.radians(rng.normal(0, e.bearing_deg))
            z = look_vector(t["kind"], t["rgb"], t["radius"], t["height"]) + rng.normal(0, e.z / math.sqrt(D), D)
            out.obj[i], out.dx[i], out.dy[i], out.valid[i], source[i] = 1.0, r * math.cos(b), r * math.sin(b), True, "sim_oracle"
            out.radius[i], out.z[i] = t["radius"] * math.exp(rng.normal(0, e.radius)), z / np.linalg.norm(z)
        out.source = tuple(source)
        return out.check()
