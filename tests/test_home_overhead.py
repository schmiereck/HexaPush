"""home_overhead: the overhead-steered home way walks to the midpoint, around cans, and faces goal B."""
import math

from robot.home_overhead import (BACKWARD, FORWARD, STOP, TURN_LEFT, TURN_RIGHT, HomeOverhead, to_robot)

MOVE = {FORWARD: (0.03, 0.0), BACKWARD: (-0.03, 0.0), TURN_LEFT: (0.0, 15.0), TURN_RIGHT: (0.0, -15.0),
        5: (0.022, 4.0), 6: (0.022, -5.0), STOP: (0.0, 0.0)}


def _run(pose, cans, tg=0, n=150):
    c = HomeOverhead(tg)
    x, y, yaw = pose
    acts = []
    for _ in range(n):
        a = c.step((x, y, yaw), cans)
        acts.append(a)
        if c.why == "done":
            break
        f, dyaw = MOVE[a]
        x, y = x + f * math.cos(yaw), y + f * math.sin(yaw)
        yaw = math.atan2(math.sin(yaw + math.radians(dyaw)), math.cos(yaw + math.radians(dyaw)))
        for k, can in enumerate(cans):     # a can the body walks into would be shoved: record it as a failure
            if can is not None:
                rx, ry = to_robot((x, y, yaw), can)
                assert not (abs(rx) < 0.12 and abs(ry) < 0.10), f"walked into can {k} at {can}"
    return (x, y, yaw), acts, c


def test_walks_to_the_midpoint_and_faces_goal_b():
    (x, y, yaw), _, c = _run((-0.40, 0.15, 2.5), [None] * 4, tg=0)
    assert c.why == "done" and math.hypot(x, y) < 0.08 and abs(math.degrees(yaw)) < 12     # goal B of task goal 0: +x
    (x, y, yaw), _, c = _run((0.40, -0.10, 0.3), [None] * 4, tg=1)
    assert c.why == "done" and abs(abs(math.degrees(yaw)) - 180) < 12


def test_backs_off_the_released_can_and_walks_around_a_can_in_the_way():
    released = (-0.50 + 0.13, 0.0)              # in the pusher, robot facing +x towards the midpoint
    foreign = (-0.25, 0.01)                     # on the straight line to the midpoint (cans stay >= 0.25 m off it)
    (x, y, yaw), acts, c = _run((-0.50, 0.0, 0.0), [released, foreign, None, None])
    assert acts[0] == BACKWARD and c.why == "done" and math.hypot(x, y) < 0.10


def test_no_pose_means_stop():
    c = HomeOverhead(0)
    assert c.step(None, [None] * 4) == STOP and c.why == "lost"


def test_escapes_a_false_wall_that_blocks_every_forward_step():
    """Live f05 run 4: lamp glare on the wood read as wall_near at (-0.29, 0.09) facing -29 deg; the shield turned each
    ARC/FORWARD into STOP and the robot stood still for 120 steps. The controller must back off, turn and walk on."""
    glare, glare_yaw = (-0.29, 0.09), math.radians(-29)
    c = HomeOverhead(0)
    x, y, yaw = glare[0], glare[1], glare_yaw
    whys = []
    for _ in range(150):
        a = c.step((x, y, yaw), [None] * 4)
        whys.append(c.why)
        if c.why == "done":
            break
        dyaw_g = math.degrees(math.atan2(math.sin(yaw - glare_yaw), math.cos(yaw - glare_yaw)))
        if a in (FORWARD, 5, 6) and math.hypot(x - glare[0], y - glare[1]) < 0.05 and abs(dyaw_g) < 20:
            a = STOP                                  # the safety shield: wall_near blocks FORWARD and ARC
        f, dyaw = MOVE[a]
        x, y = x + f * math.cos(yaw), y + f * math.sin(yaw)
        yaw = math.atan2(math.sin(yaw + math.radians(dyaw)), math.cos(yaw + math.radians(dyaw)))
    assert "escape" in whys and c.why == "done" and math.hypot(x, y) < 0.10
