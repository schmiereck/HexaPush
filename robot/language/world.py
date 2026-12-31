"""What the resolver knows about the table. Independent of the planner: world_from_e3a() is the only bridge."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CAN_COLORS = ("red", "green", "blue", "yellow")      # SPEC §1 can index 0..3
XY = tuple[float, float]


@dataclass
class WorldState:
    pose: tuple[float, float, float] | None          # x, y, yaw in table frame; None = robot does not know where it is
    cans: dict[int, XY] = field(default_factory=dict)       # known cans only
    can_sigma: dict[int, float] = field(default_factory=dict)
    carried: int | None = None                       # can index in the gripper
    head_pan_deg: float = 0.0
    pose_sigma: float = 0.05
    yaw_sigma_deg: float = 6.0
    seen: frozenset[int] = frozenset()               # cans in the picture right now; the others are only remembered

    def sigma(self, can: int) -> float:
        return self.can_sigma.get(can, 0.05)


def world_from_e3a(st, cs=None, active_can: int | None = None, seen_sigma: float = 0.05,
                   age_sigma: float = 0.002, max_sigma: float = 0.15) -> WorldState:
    """E3aState + CaptureState (duck-typed) -> WorldState. E3aState carries no can covariance, so the can sigma is a
    simple guess growing with age. CaptureState only says that the *target* can is in the gripper: active_can names it."""
    cans, sig = {}, {}
    for k in range(len(CAN_COLORS)):
        x, y = float(st.cans_world_xy[k][0]), float(st.cans_world_xy[k][1])
        if bool(st.can_known[k]) and math.isfinite(x) and math.isfinite(y):
            cans[k] = (x, y)
            sig[k] = min(max_sigma, seen_sigma + age_sigma * float(st.can_age_steps[k]))
    carried = active_can if cs is not None and cs.pixel_target_in_pusher else None
    pose = tuple(float(p) for p in st.pose_xy_yaw) if st.pose_valid else None
    return WorldState(pose, cans, sig, carried, float(st.head_pan_deg), float(st.sigma_pos), float(st.sigma_yaw_deg),
                      frozenset(k for k in cans if int(st.can_age_steps[k]) == 0))


def world_from_status(s: dict) -> WorldState:
    """GET /status (CommandStack.status) -> WorldState, for whoever only has the link."""
    idx = CAN_COLORS.index
    pose = None if s.get("pose") is None or s.get("failed") == "pose_unknown" else tuple(float(p) for p in s["pose"])
    return WorldState(pose, {idx(c): (float(xy[0]), float(xy[1])) for c, xy in s["cans"].items()}, {}, None if s["held"] is None else idx(s["held"]),
                      float((s.get("head_deg") or [0.0])[0]), seen=frozenset(idx(c) for c in s.get("seen", ())))
