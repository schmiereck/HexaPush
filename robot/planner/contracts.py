"""Port contracts between the planner levels (SPEC v0.3 §7.2 E3aState, §7.3 CaptureState and Subgoal)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STOP, FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT, ARC_LEFT, ARC_RIGHT = 0, 1, 2, 3, 4, 5, 6
LOOK_LEFT, LOOK_RIGHT, LOOK_DOWN, LOOK_HOME = 9, 10, 11, 12
LOCOMOTION = (FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT, ARC_LEFT, ARC_RIGHT)

LOOK_NONE, LOOK_GOAL_A, LOOK_GOAL_B, LOOK_SCAN = -1, 4, 5, 6
LOOK_PAN_LEFT, LOOK_PAN_RIGHT = 7, 8
MAUL_NONE = -1


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_body(pose, xy) -> np.ndarray:
    x, y, th = pose
    dx, dy = xy[0] - x, xy[1] - y
    c, s = math.cos(th), math.sin(th)
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def to_world(pose, rel) -> np.ndarray:
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return np.array([x + c * rel[0] - s * rel[1], y + s * rel[0] + c * rel[1]])


@dataclass
class E3aState:
    """What the spatial memory knows (subset of SPEC §7.2 used by the stack)."""
    pose_xy_yaw: np.ndarray            # [3] table frame
    pose_valid: bool
    cov_pose: np.ndarray               # [3,3]
    cans_world_xy: np.ndarray          # [4,2]
    can_known: np.ndarray              # [4] bool (can_conf above the map's 'on' level)
    can_age_steps: np.ndarray          # [4]
    goals_world_xy: np.ndarray = field(default_factory=lambda: np.array([[-0.75, 0.0], [0.75, 0.0]]))
    head_pan_deg: float = 0.0
    goal_bearing_deg: tuple = (None, None)   # camera bearing of goal A/B this frame if seen (final yaw lock)
    steps_since_goal_fix: int = 0

    @property
    def sigma_pos(self) -> float:
        return float(math.sqrt(max(self.cov_pose[0, 0], self.cov_pose[1, 1])))

    @property
    def sigma_yaw_deg(self) -> float:
        return float(math.degrees(math.sqrt(max(float(self.cov_pose[2, 2]), 0.0))))

    def cans_body(self) -> np.ndarray:
        return np.stack([to_body(self.pose_xy_yaw, c) for c in self.cans_world_xy])


@dataclass
class CaptureState:
    pixel_target_in_pusher: bool = False
    pixel_any_in_pusher: bool = False
    capture_votes: int = 0
    capture_window: int = 8
    creep_remaining: int = 0
    front_rail_dist_m: float = float("nan")


@dataclass
class Subgoal:
    subgoal_body_xy: np.ndarray        # [2] relative target point
    target_yaw_body_rad: float = float("nan")
    tol_pos_m: float = 0.06
    tol_yaw_rad: float = math.radians(12)
    look_target: int = LOOK_NONE
    maul_freigabe: int = MAUL_NONE
    wand_schieben_ok: bool = False
    hold_stop: bool = False
    reverse_ok: bool = False           # E2 may back straight off (release); not in §7.3 yet, proposed extension
    carrying: bool = False             # E2 steers with gentle ARC instead of on-the-spot TURN so can stays in pusher
    clear_can: int = MAUL_NONE         # >=0: E3b stood on top of mapped can k without seeing/capturing it -> clear phantom
    phase_tag: str = ""                # diagnostics only; E2/E1 never branch on it
