import math

from robot.home_check import ACTION_BACKWARD, ACTION_FORWARD, ACTION_TURN_LEFT, HomeCheck


def _run(check, world):
    """world(robot_x, yaw) -> (goal_rel, vis); robot on the x axis, goal A at x = -0.75; returns actions taken."""
    x, yaw, acts = 0.40, 0.0, []
    for _ in range(80):
        rel, vis = world(x, yaw)
        a = check.step(rel, vis)
        if a is None:
            return x, yaw, acts
        acts.append(a)
        if a == ACTION_TURN_LEFT:
            yaw += math.radians(14.9)
        elif a == ACTION_FORWARD:
            x += 0.03 * math.cos(yaw)
        elif a == ACTION_BACKWARD:
            x -= 0.03 * math.cos(yaw)
    raise AssertionError("check did not finish")


def _goal_a(x, yaw):
    dx, dy = -0.75 - x, 0.0
    rel = (math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy)
    seen = abs(math.degrees(math.atan2(rel[1], rel[0]))) < 26
    return rel, 0.95 if seen else 0.0


def test_stopped_short_walks_back_to_the_midpoint():
    c = HomeCheck()
    c.start()
    x, _, acts = _run(c, _goal_a)          # stopped 0.40 m short (towards goal B), goal A 1.15 m behind
    assert c.result.startswith("ok")
    assert abs(x) <= 0.08 + 0.03
    assert ACTION_TURN_LEFT in acts and ACTION_FORWARD in acts


def test_at_the_midpoint_only_turns_and_looks():
    c = HomeCheck()
    c.start()

    def world(x, yaw):
        return _goal_a(0.0, yaw)
    _, _, acts = _run(c, world)
    assert c.result.startswith("ok")
    assert ACTION_FORWARD not in acts and ACTION_BACKWARD not in acts


def test_goal_never_seen_gives_up():
    c = HomeCheck()
    c.start()
    _, _, acts = _run(c, lambda x, yaw: ((1.0, 0.0), 0.0))
    assert c.result == "goal_not_found"
    assert len(acts) == c.max_turn


def test_too_close_to_goal_a_backs_off():
    c = HomeCheck()
    c.start()

    def world(x, yaw):
        return _goal_a(x - 0.75, yaw)       # robot at -0.35: 0.40 m from goal A
    _, _, acts = _run(c, world)
    assert c.result.startswith("ok")
    assert ACTION_BACKWARD in acts and ACTION_FORWARD not in acts
