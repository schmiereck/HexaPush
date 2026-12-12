import math

import pytest

from robot.live_approach import parse_start, parse_target, stop_reason, tilt_at
from sim.safety_detector import ACTION_ARC_LEFT, ACTION_BACKWARD, ACTION_FORWARD

NO_CANS = [None] * 4


def test_parse_start_faces_goals_with_offset():
    assert parse_start("-0.45,0,B")[2] == pytest.approx(0.0)
    assert parse_start("0.45,0,A")[2] == pytest.approx(180.0) or parse_start("0.45,0,A")[2] == pytest.approx(-180.0)
    x, y, yaw = parse_start("0,0.2,B+30")
    assert (x, y) == (0.0, 0.2)
    assert yaw == pytest.approx(math.degrees(math.atan2(-0.2, 0.75)) + 30.0)
    assert parse_start("0.1,-0.1,-170")[2] == pytest.approx(-170.0)
    with pytest.raises(ValueError):
        parse_start("0,0")


def test_parse_target():
    assert parse_target("b") == ("B", None)
    assert parse_target("can:3") == ("can", 3)
    assert parse_target("none") == ("none", None)
    with pytest.raises(ValueError):
        parse_target("can:4")


def test_limits_stop_before_the_rail_and_backwards_too():
    assert stop_reason((0.50, 0.0, 0.0), NO_CANS, ACTION_FORWARD, None) is None
    assert stop_reason((0.58, 0.0, 0.0), NO_CANS, ACTION_FORWARD, None) == "limit"
    # facing the rail but driving backwards away from it: fine
    assert stop_reason((0.58, 0.0, 0.0), NO_CANS, ACTION_BACKWARD, None) is None
    # side rail on an oblique approach
    assert stop_reason((0.3, 0.26, math.radians(30)), NO_CANS, ACTION_ARC_LEFT, None) == "limit"


def test_cans_in_corridor_and_target_can():
    pose = (0.0, 0.0, 0.0)
    cans = [(0.20, 0.05), None, (0.20, 0.30), None]
    assert stop_reason(pose, cans, ACTION_FORWARD, None) == "can_0_in_corridor"
    # the target can is approached until stop_m, then the run ends
    assert stop_reason(pose, cans, ACTION_FORWARD, 0) == "target_reached"
    assert stop_reason(pose, [(0.40, 0.0), None, None, None], ACTION_FORWARD, 0) is None
    # a can beside the robot (outside the corridor) does not stop it
    assert stop_reason(pose, [None, None, (0.20, 0.30), None], ACTION_FORWARD, None) is None
    # backwards: a can behind blocks, one in front does not
    assert stop_reason(pose, [(-0.15, 0.0), None, None, None], ACTION_BACKWARD, None) == "can_0_in_corridor"
    assert stop_reason(pose, [(0.15, 0.0), None, None, None], ACTION_BACKWARD, None) is None


def test_tilt_alternates_per_period():
    assert [tilt_at(c, 3.0) for c in (0, 2.9, 3.0, 5.9, 6.0)] == [0.0, 0.0, -10.0, -10.0, 0.0]
    assert tilt_at(4.0, 0.0, -10.0) == -10.0
    assert tilt_at(0.5, 3.0, -10.0) == -10.0


def test_forward_holds_heading_with_short_arcs():
    from robot.live_approach import steer
    from sim.safety_detector import ACTION_ARC_RIGHT

    assert steer(ACTION_FORWARD, 0.0, math.radians(-3)) == ACTION_FORWARD
    assert steer(ACTION_FORWARD, 0.0, math.radians(-8)) == ACTION_ARC_LEFT
    assert steer(ACTION_FORWARD, 175.0, math.radians(-178)) == ACTION_ARC_RIGHT    # wraps at +-180
    assert steer(ACTION_FORWARD, None, 1.0) == ACTION_FORWARD
    assert steer(ACTION_BACKWARD, 0.0, math.radians(-20)) == ACTION_BACKWARD


def test_backing_away_from_the_reached_target_can_is_allowed():
    pose = (0.0, 0.0, 0.0)
    cans = [(0.20, 0.0), None, None, None]
    assert stop_reason(pose, cans, ACTION_FORWARD, 0) == "target_reached"
    assert stop_reason(pose, cans, ACTION_BACKWARD, 0) is None
