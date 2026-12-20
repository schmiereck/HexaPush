"""E2: task-free waypoint and look compass (SPEC v0.3 §7.4.1). Subgoal + E3aState -> one action of actions_v1.

Order per step:
    hold_stop                    STOP
    look_target goal A/B / scan  pan the head towards the goal's expected bearing (LOOK_LEFT/RIGHT, 15 deg each, no gait
                                 drift) while it is within the pan range, else turn the body; scan turns on the spot
    head not home                LOOK_HOME before walking (the encoder's percept is best straight ahead)
    reverse_ok and target behind BACKWARD
    at the point                 turn to target_yaw (by the camera's own bearing of goal A/B when the expert asked to face
                                 it and it is in the image), else STOP
    else                         bearing > turn_deg: TURN; > arc_deg: ARC; else FORWARD
phase_tag is never read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, LOOK_GOAL_A, LOOK_GOAL_B, LOOK_HOME, LOOK_LEFT,
                        LOOK_NONE, LOOK_PAN_LEFT, LOOK_PAN_RIGHT, LOOK_RIGHT, LOOK_SCAN, STOP, TURN_LEFT, TURN_RIGHT,
                        E3aState, Subgoal, to_body)


@dataclass
class CompassParams:
    turn_deg: float = 20.0
    arc_deg: float = 7.0
    # Real / sim_s1_v7 asymmetric gait turning radii (ARC_LEFT +3.5 deg / 2.4 cm -> R~0.39 m, ARC_RIGHT -6.3 deg -> R~0.22 m):
    # if a close target requires tighter curvature than ARC can achieve, turn on the spot instead of orbiting past it.
    arc_radius_left_m: float = 0.35
    arc_radius_right_m: float = 0.22
    # Real carrying asymmetry (NetResearch 884c3c1, live vh7 L1): ARC_L with can stalls 51% (+1.95 deg) and ARC_R
    # stalls 25% (-5.45 deg); against a side rail ARC stalls 64-98%. Switch to crisp TURN earlier so pushed cans
    # steer back toward the goal centre instead of sliding along the rail.
    carry_turn_left_deg: float = 32.0
    carry_turn_right_deg: float = 42.0
    carry_rail_turn_deg: float = 18.0
    pan_max_deg: float = 45.0      # look by panning only this far; beyond, turn the body
    pan_step_deg: float = 15.0
    look_head: bool = False        # True: pan the head (v17t bearings are camera-relative under pan: off by default)


class Compass:
    def __init__(self, params: CompassParams | None = None):
        self.p = params or CompassParams()

    def step(self, sg: Subgoal, st: E3aState) -> int:
        p = self.p
        if sg.hold_stop:
            return STOP
        pan = st.head_pan_deg
        if sg.look_target in (LOOK_PAN_LEFT, LOOK_PAN_RIGHT):
            if sg.look_target == LOOK_PAN_LEFT:
                if pan < -1.0:
                    return LOOK_HOME
                if pan < p.pan_max_deg - p.pan_step_deg / 2:
                    return LOOK_LEFT
                return STOP
            if pan > 1.0:
                return LOOK_HOME
            if pan > -p.pan_max_deg + p.pan_step_deg / 2:
                return LOOK_RIGHT
            return STOP
        if sg.look_target in (LOOK_GOAL_A, LOOK_GOAL_B, LOOK_SCAN):
            if sg.look_target == LOOK_SCAN:
                return TURN_LEFT
            g = st.goals_world_xy[sg.look_target - LOOK_GOAL_A]
            gb = to_body(st.pose_xy_yaw, g)
            b = math.degrees(math.atan2(gb[1], gb[0]))
            if p.look_head and (abs(b) <= p.pan_max_deg + p.pan_step_deg / 2 or sg.carrying):
                tgt_pan = max(-p.pan_max_deg, min(p.pan_max_deg, b))
                # Wider deadband once already panned prevents +-5 deg E3a yaw noise from ping-ponging 30<->45 deg (vh6 L2)
                db = p.pan_step_deg * (0.65 if abs(pan) > 1.0 else 0.5)
                if tgt_pan - pan > db:
                    return LOOK_LEFT
                if tgt_pan - pan < -db:
                    return LOOK_RIGHT
                return STOP                 # head on the goal: wait one frame for the fix
            return TURN_LEFT if b > 0 else TURN_RIGHT
        if abs(pan) > 1.0:
            return LOOK_HOME
        dx, dy = float(sg.subgoal_body_xy[0]), float(sg.subgoal_body_xy[1])
        d = math.hypot(dx, dy)
        b = math.degrees(math.atan2(dy, dx))
        if sg.reverse_ok and dx < 0 and abs(dy) < max(0.05, 0.5 * abs(dx)):
            return BACKWARD if d > sg.tol_pos_m else STOP
        if d <= sg.tol_pos_m:
            if math.isnan(sg.target_yaw_body_rad):
                return STOP
            e = math.degrees(sg.target_yaw_body_rad)
            if abs(e) <= math.degrees(sg.tol_yaw_rad):
                return STOP
            return TURN_LEFT if e > 0 else TURN_RIGHT
        if sg.carrying:
            if abs(b) <= p.arc_deg:
                return FORWARD
            y, th = float(st.pose_xy_yaw[1]), float(st.pose_xy_yaw[2])
            # Pushing into a side rail (|y| > 0.20, heading toward rail): counter-steer back into table with TURN
            into_rail = (y > 0.20 and math.sin(th) > 0.15) or (y < -0.20 and math.sin(th) < -0.15)
            lim = p.carry_rail_turn_deg if into_rail else (p.carry_turn_left_deg if b > 0 else p.carry_turn_right_deg)
            if abs(b) <= lim:
                return ARC_LEFT if b > 0 else ARC_RIGHT
            return TURN_LEFT if b > 0 else TURN_RIGHT
        if abs(b) > p.turn_deg:
            return TURN_LEFT if b > 0 else TURN_RIGHT
        if abs(b) > p.arc_deg:
            r_arc = p.arc_radius_left_m if b > 0 else p.arc_radius_right_m
            if r_arc > 0 and 2.0 * abs(math.sin(math.radians(b))) / max(d, 1e-3) > 1.0 / r_arc:
                return TURN_LEFT if b > 0 else TURN_RIGHT
            return ARC_LEFT if b > 0 else ARC_RIGHT
        return FORWARD


__all__ = ["Compass", "CompassParams", "LOOK_NONE"]
