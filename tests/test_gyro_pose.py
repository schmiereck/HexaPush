import math

import numpy as np
import pytest

from robot.planner.gyro_pose import GyroPose
from robot.planner.orient import GOALS

FWD, TL = 1, 3
NONE = np.zeros((6, 2)), np.zeros(6)


def sight(true, goals=(0, 1)):
    """What the encoder would say about the goals from this true pose."""
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    c, s = math.cos(true[2]), math.sin(true[2])
    for g in goals:
        dx, dy = GOALS[g][0] - true[0], GOALS[g][1] - true[1]
        pos[4 + g], vis[4 + g] = (c * dx + s * dy, -s * dx + c * dy), 1.0
    return pos, vis


def test_stuck_robot_does_not_turn_in_its_mind():
    with_gyro, without = GyroPose(yaw0=0.0), GyroPose(yaw0=0.0)
    for q, angle in ((with_gyro, 40.0), (without, None)):
        q.gyro(angle)                       # the first frame comes before the first action, as live
        q.observe(*NONE)
        for t in range(15):
            q.move(TL, 1.0)
            q.gyro(angle)
            q.observe(*NONE)
    assert math.degrees(with_gyro.pose[2]) == pytest.approx(0.0, abs=0.1)
    assert abs(math.degrees(without.pose[2])) > 90 and without.blind == 16 and with_gyro.blind == 1
    assert with_gyro.cov[2, 2] < without.cov[2, 2] / 5


def test_turn_is_taken_from_the_gyro_across_360():
    q = GyroPose(yaw0=math.pi)
    for t in range(31):
        q.gyro(12.0 * t)
        q.move(TL if t else 0, 1.0)
        q.observe(*NONE)
    assert abs(math.remainder(q.pose[2] - math.pi - math.radians(360.0), math.tau)) < 1e-6


def test_missing_values_do_not_count_a_turn_twice():
    q = GyroPose(yaw0=0.0)
    q.gyro(0.0)
    q.observe(*NONE)
    for angle in (None, 32.0, 48.0):        # truth turns 16 deg a step; the second step has no value
        q.move(TL, 1.0)
        q.gyro(angle)
        q.observe(*NONE)
    assert math.degrees(q.pose[2]) == pytest.approx(16.15 + 16.15 + 16.0, abs=0.1)


def test_goals_correct_place_and_heading():
    true = np.array([0.2, 0.15, 0.1])
    q = GyroPose()
    q.reanchor((0.05, 0.0, -0.1), (0.15, 0.15, 0.3), {})
    for t in range(12):
        q.gyro(5.0)
        q.observe(*sight(true, (1,)))
        q.gyro(5.0)
    assert np.hypot(*(q.pose[:2] - true[:2])) < 0.08 and abs(q.pose[2] - true[2]) < 0.15
    assert q.fixes == 12


def test_sighting_far_off_is_refused_until_it_repeats():
    q = GyroPose(yaw0=0.0)
    wrong = sight((0.0, 0.0, 2.0), (0,))
    before = q.pose.copy()
    q.gyro(0.0)
    q.observe(*wrong)
    assert np.allclose(q.pose, before)
    for _ in range(30):
        q.gyro(0.0)
        q.observe(*sight((0.0, 0.0, 2.0)))
    assert abs(math.remainder(q.pose[2] - 2.0, math.tau)) < 0.1


def test_one_false_board_needs_long_to_turn_a_heading_the_gyro_confirms():
    q = GyroPose(yaw0=0.0)
    for _ in range(15):                                     # the first doubt (8 frames) is not enough any more
        q.gyro(0.0)
        q.observe(*sight((0.0, 0.0, 2.0), (0,)))
    assert abs(math.degrees(q.pose[2])) < 5


def test_rail_stops_the_robot():
    q = GyroPose()
    q.reanchor((0.0, 0.25, math.pi / 2), (0.03, 0.03, 0.09), {})
    for t in range(20):                                     # pushes into the side rail
        q.gyro(0.0)
        q.observe(*NONE)
        q.move(FWD, 1.0)
        assert t != 1 or q.pose[1] == pytest.approx(0.25 + 0.0315 / 2, abs=1e-3)
    assert q.pose[1] == pytest.approx(0.28) and abs(q.pose[0]) < 0.01
    q.reanchor((0.0, 0.27, -math.pi / 2), (0.03, 0.03, 0.09), {})
    q.gyro(0.0)
    q.observe(*NONE)                                        # away from it: the whole way
    assert q.pose[1] == pytest.approx(0.27 - 0.0315, abs=1e-3)


def test_goals_with_turned_head_do_not_count():
    q = GyroPose(pan_max=65.0)
    q.gyro(0.0)
    q.observe(*sight((0.3, 0.0, 0.5)), pan=30.0)
    assert np.allclose(q.pose, 0.0)


def test_turn_between_last_frame_and_outside_pose_is_not_added():
    q = GyroPose(yaw0=0.0)
    q.gyro(0.0)
    q.observe(*NONE)
    q.reanchor((0.0, 0.0, 1.0), (0.03, 0.03, 0.09), {})     # waiting: the last step turned on by 7 deg after the frame
    q.standing(7.0)
    q.gyro(7.0)
    q.observe(*NONE)
    assert q.pose[2] == pytest.approx(1.0)


def test_new_pose_from_outside():
    q = GyroPose()
    q.reanchor((0.3, -0.1, 1.0), (0.03, 0.03, 0.09), {2: (0.1, 0.2)})
    assert q.pending is None and np.allclose(q.pose, (0.3, -0.1, 1.0)) and list(q.cans_known()) == [False, False, True, False]
    q.move(FWD, 1.0)
    q.gyro(10.0)
    q.observe(*NONE)
    assert np.hypot(*(q.pose[:2] - (0.3, -0.1))) == pytest.approx(0.0315, abs=1e-3)


def test_bearing_head_replaces_the_bearing_of_one_frame():
    true = (0.2, 0.15, 0.1)
    pos, vis = sight(true, goals=(1,))
    right = math.degrees(math.atan2(pos[5, 1], pos[5, 0]))
    d = math.hypot(*pos[5])
    pos[5] = d, 0.0                                         # position head: squeezed to the middle
    plain, helped, half = GyroPose(), GyroPose(), GyroPose()
    for q in (plain, helped, half):
        q.reanchor((0.2, 0.0, 0.1), (0.15, 0.15, 0.03), {})
        for t in range(20):
            q.gyro(0.0)
            if q is helped or (q is half and t == 0):
                q.bearing((float("nan"), right))            # goal A not usable: must not matter
            q.observe(pos, vis)
    assert abs(helped.pose[1] - 0.15) < 0.03 < abs(plain.pose[1] - 0.15)
    assert abs(half.pose[1] - 0.15) > 0.03                  # one frame only


def test_bearing_head_places_the_cans_and_keeps_the_distance():
    """The position head puts red 40 deg too far left; the bearing head knows better, for one frame."""
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = 0.25 * np.array([math.cos(math.radians(40)), math.sin(math.radians(40))]), 1.0
    q = GyroPose()
    q.gyro(0.0)
    q.bearing((float("nan"),) * 2, (-5.0, 80.0, float("nan"), 0.0))
    q.observe(pos, vis)
    want = 0.25 * np.array([math.cos(math.radians(-5)), math.sin(math.radians(-5))])
    assert np.allclose(q.cans_world()[0], want, atol=1e-6) and list(q.cans_known()) == [True, False, False, False]
    assert np.allclose(pos[0], 0.25 * np.array([math.cos(math.radians(40)), math.sin(math.radians(40))]))   # not changed for others
    r = GyroPose()
    for _ in range(2):
        r.gyro(0.0)
        r.bearing((float("nan"),) * 2)                      # goals only: the cans stay with the position head
        r.observe(pos, vis)
    assert np.allclose(r.cans_world()[0], pos[0], atol=1e-6)


def red_can(pose, at):
    """Percept of the red can only, standing at this place, from this true pose."""
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = at[0] - pose[0], at[1] - pose[1]
    pos[0], vis[0] = (c * dx + s * dy, -s * dx + c * dy), 1.0
    return pos, vis


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("on", [True, False])
def test_can_behind_the_rail_moves_the_pose_back(on, side):
    """vd12_1: the robot slid back to the middle and still believed it stood at the rail."""
    true, own = (-0.1, 0.0, side * math.pi / 2), (-0.1, side * 0.24, side * math.pi / 2)
    q = GyroPose(rail_pose=on)
    q.reanchor(own, (0.08, 0.08, 0.05), {})
    for _ in range(30):
        q.gyro(0.0)
        q.move(TL, 0.0)
        q.observe(*red_can(true, (-0.1, side * 0.36)))
    left = abs(q.pose[1] - true[1])
    assert (left < 0.10) == on and (q.rail_fixes > 0) == on
    assert abs(q.pose[2] - own[2]) < 0.02                       # the heading stays with the gyro


def test_can_at_the_rail_leaves_a_right_pose_alone():
    """Also with a distance 4 cm too long, with the head turned, and for the can in the pusher."""
    true = (0.0, 0.2, math.pi / 2)
    q = GyroPose(rail_pose=True)
    q.reanchor(true, (0.05, 0.05, 0.05), {})
    pos, vis = red_can(true, (0.0, 0.40))
    q.gyro(0.0)
    q.observe(pos, vis)
    far = red_can(true, (0.0, 0.70))
    q.gyro(0.0)
    q.observe(*far, pan=30.0)
    q.set_carried(0)
    q.gyro(0.0)
    q.observe(*far)
    assert q.rail_fixes == 0 and abs(q.pose[1] - 0.2) < 0.005


@pytest.mark.parametrize("on, y, yaw, action, back", [
    (True, 0.24, math.pi / 2, TL, 0.033), (True, -0.24, -math.pi / 2, TL, 0.033),       # in front of a side rail
    (True, 0.24, -math.pi / 2, TL, 0.0), (True, 0.0, math.pi / 2, TL, 0.0),             # back to it; in the open
    (True, 0.24, math.pi / 2, 9, 0.0), (False, 0.24, math.pi / 2, TL, 0.0)])            # head only; switched off
def test_turning_in_front_of_a_rail_pushes_the_robot_back(on, y, yaw, action, back):
    q = GyroPose(rail_pose=on)
    q.reanchor((0.0, y, yaw), (0.05, 0.05, 0.05), {})
    q.gyro(0.0)
    q.observe(*NONE)
    for _ in range(10):
        q.move(action, 1.0)
        q.gyro(0.0)
        q.observe(*NONE)
    assert abs(y) - abs(q.pose[1]) == pytest.approx(back, abs=1e-6) and abs(q.pose[0]) < 1e-6


def test_goal_bearing_factor_moves_the_robot_sideways_only_while_carrying():
    from robot.planner.command_stack import CommandStack, goal_commands

    def believed_y(held, factor):
        q = GyroPose(yaw0=0.0)
        s = CommandStack(None, goal_commands(5), q, origin="planner", goal_bearing_carrying=factor)
        s.held = held
        q.pose[:] = (0.50, 0.06, 0.0)
        pos, vis = np.zeros((6, 2)), np.zeros(6)
        pos[5], vis[5] = (0.25, 0.0), 1.0
        for _ in range(6):
            q.bearing([0.0, -20.0])                     # goal B 20 deg to the right: the robot stands left of the middle
            s.observe(pos, vis, 0.0)
        return float(q.pose[1])

    assert believed_y(2, 1.27) > believed_y(2, 1.0) + 0.003
    assert believed_y(None, 1.27) == believed_y(None, 1.0) == believed_y(2, 1.0)


@pytest.mark.parametrize("sure, moves", [(0.6, False), (0.89, False), (0.95, True)])
def test_only_a_sure_goal_sighting_moves_the_pose(sure, moves):
    """Weak ones are mostly far off; they still count as "a goal was in view", and cans go on the map from 0.5 on as before."""
    q = GyroPose()
    pos, vis = sight((0.10, 0.05, 0.0), goals=(1,))
    vis[5] = sure
    pos[0], vis[0] = (0.30, 0.0), 0.6
    q.gyro(0.0)
    q.observe(pos, vis)
    assert (abs(q.pose[0]) > 1e-3) == moves
    assert q.fixes == 1 and q.cans_known()[0]
