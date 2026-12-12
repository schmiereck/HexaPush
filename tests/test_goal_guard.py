import numpy as np

from robot.goal_guard import GoalGuard

FWD, TURN_L = 1, 3


def _percept(goal_d: float, bearing_deg: float = 0.0, slot: int = 5, vis: float = 0.9):
    pos = np.zeros((6, 2))
    a = np.radians(bearing_deg)
    pos[slot] = [goal_d * np.cos(a), goal_d * np.sin(a)]
    v = np.zeros(6)
    v[slot] = vis
    return pos, v


def test_goal_that_comes_nearer_is_never_blocked():
    gg = GoalGuard()
    d = 1.1
    for _ in range(25):
        pos, vis = _percept(d + 0.05 * np.sin(d * 40))     # +-5 cm noise
        assert gg.filter(pos, vis)[5] > 0.5
        gg.move(FWD, 1.0)
        d -= 0.03
    assert gg.blocks == 0


def test_goal_reading_that_stays_while_walking_is_blocked():
    gg = GoalGuard()
    out = []
    for _ in range(20):
        pos, vis = _percept(0.88)                           # d09 run 7: robot pushes the rail, reading stays ~0.9 m
        out.append(gg.filter(pos, vis)[5] > 0.5)
        gg.move(FWD, 1.0)
    assert gg.blocks >= 1
    first = out.index(False)
    assert first >= 9                                       # only after ~0.27 m of walking
    assert out[first:first + gg.block_steps] == [False] * gg.block_steps


def test_turning_on_the_spot_or_goal_to_the_side_is_not_checked():
    gg = GoalGuard()
    for _ in range(30):
        pos, vis = _percept(0.8)
        assert gg.filter(pos, vis)[5] > 0.5
        gg.move(TURN_L, 1.0)                                # no forward motion
    gg2 = GoalGuard()
    for _ in range(30):
        pos, vis = _percept(0.8, bearing_deg=60.0)
        assert gg2.filter(pos, vis)[5] > 0.5
        gg2.move(FWD, 1.0)
    assert gg.blocks == 0 and gg2.blocks == 0


def test_cans_are_untouched():
    gg = GoalGuard()
    pos, vis = _percept(0.88)
    vis[0] = 0.9
    for _ in range(20):
        out = gg.filter(pos, vis)
        assert out[0] == 0.9
        gg.move(FWD, 1.0)
