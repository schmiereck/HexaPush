"""can_guard: the home phase never walks into a can it sees ahead and never carries one home."""
import numpy as np

from robot.can_guard import CanGuard, CanGuardParams
from robot.target_memory import FRONT
from sim.safety_detector import (ACTION_ARC_LEFT, ACTION_ARC_RIGHT, ACTION_BACKWARD, ACTION_FORWARD, ACTION_LOOK_HOME, ACTION_STOP,
                                 ACTION_TURN_LEFT, ACTION_TURN_RIGHT)


def _percept(k=None, xy=(0.0, 0.0), p=0.95):
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    if k is not None:
        pos[k], vis[k] = xy, p
    return pos, vis


def test_released_can_ahead_turns_away_instead_of_arcing_into_it():
    """Live d19 run 4: after backing off, the released blue can stood 0.17 m ahead and the FSM arced at the goal."""
    g = CanGuard()
    act, why = g.filter(ACTION_ARC_LEFT, *_percept(2, (0.17, 0.05)), False)
    assert why == "ahead" and act == ACTION_TURN_RIGHT          # can on the left -> turn right
    act, _ = CanGuard().filter(ACTION_FORWARD, *_percept(2, (0.20, -0.04)), False)
    assert act == ACTION_TURN_LEFT


def test_foreign_can_in_pusher_backs_off():
    g = CanGuard()
    act, why = g.filter(ACTION_TURN_LEFT, *_percept(2, (FRONT + 0.04, 0.01)), True)
    assert (act, why) == (ACTION_BACKWARD, "pusher")


def test_pixel_bit_on_bare_table_is_ignored_without_a_seen_can():
    """Live d20: the colour-free bit fired on the bright bare table (10 of 96 fires true) and kept backing the robot."""
    g = CanGuard()
    assert g.filter(ACTION_FORWARD, *_percept(), True) == (ACTION_FORWARD, None)
    assert g.filter(ACTION_TURN_LEFT, *_percept(1, (FRONT + 0.40, 0.0)), True) == (ACTION_TURN_LEFT, None)
    g = CanGuard(CanGuardParams(pixel_needs_net=False))
    assert g.filter(ACTION_FORWARD, *_percept(), True) == (ACTION_BACKWARD, "pusher")


def test_turning_into_a_can_beside_the_body_backs_off_first():
    """Live d20 run 1: blue 12 cm ahead, 12-15 cm left; TURN_LEFT swept it 7 cm with wing and legs."""
    g = CanGuard()
    assert g.filter(ACTION_TURN_LEFT, *_percept(2, (0.12, 0.14)), False) == (ACTION_BACKWARD, "side")
    assert g.filter(ACTION_TURN_RIGHT, *_percept(2, (0.12, -0.14)), False) == (ACTION_BACKWARD, "side")
    # turning away from it, or the can far enough ahead or aside: no change
    assert g.filter(ACTION_TURN_RIGHT, *_percept(2, (0.12, 0.14)), False) == (ACTION_TURN_RIGHT, None)
    assert g.filter(ACTION_TURN_LEFT, *_percept(2, (FRONT + 0.20, 0.14)), False) == (ACTION_TURN_LEFT, None)
    assert g.filter(ACTION_TURN_LEFT, *_percept(2, (0.12, 0.30)), False) == (ACTION_TURN_LEFT, None)


def test_no_can_or_can_aside_or_far_leaves_the_fsm_alone():
    g = CanGuard()
    for pos, vis in (_percept(), _percept(1, (0.25, 0.20)), _percept(1, (FRONT + 0.40, 0.0)), _percept(1, (0.2, 0.0), p=0.3)):
        for a in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
            assert g.filter(a, pos, vis, False) == (a, None)
    assert g.fired_ahead == 0 and g.fired_pusher == 0


def test_turns_stops_and_backing_are_never_replaced_by_ahead():
    g = CanGuard()
    for a in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT, ACTION_STOP, ACTION_BACKWARD):
        assert g.filter(a, *_percept(0, (0.18, 0.0)), False) == (a, None)


def test_nearest_can_decides_the_turn():
    g = CanGuard()
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = (0.30, -0.05), 0.9      # farther, right
    pos[3], vis[3] = (0.16, 0.06), 0.9       # nearer, left
    assert g.filter(ACTION_FORWARD, pos, vis, False) == (ACTION_TURN_RIGHT, "ahead")


def test_pixel_rule_can_be_switched_off():
    g = CanGuard(CanGuardParams(back_on_pixel=False))
    assert g.filter(ACTION_STOP, *_percept(2, (FRONT + 0.04, 0.0)), True) == (ACTION_STOP, None)


def test_memory_keeps_a_can_that_left_the_view_beside_the_body():
    """Live d21 run 6: red 12 cm ahead / 14 cm right was out of view; TURN_RIGHT swept it 10 cm."""
    g = CanGuard()
    g.observe(*_percept(0, (0.25, -0.15)), 0.0, 0.0)          # seen ahead-right
    for _ in range(4):                                         # walks forward, can drifts aside and out of view
        g.move(ACTION_FORWARD)
        g.observe(*_percept(), 0.0, 0.0)
    assert 0 in g.mem_pos
    x, y = g.mem_pos[0]
    assert x < 0.22 and y < -0.09
    assert g.filter(ACTION_TURN_RIGHT, *_percept(), False) == (ACTION_BACKWARD, "side")
    assert g.filter(ACTION_TURN_LEFT, *_percept(), False) == (ACTION_TURN_LEFT, None)


def test_memory_drops_a_can_in_view_that_is_not_seen_and_old_ones():
    g = CanGuard()
    g.observe(*_percept(1, (0.40, 0.0)), 0.0, 0.0)
    g.observe(*_percept(), 0.0, 0.0)                           # straight ahead in view but unseen -> gone
    assert 1 not in g.mem_pos
    g.observe(*_percept(1, (0.15, 0.18)), 0.0, 0.0)
    for _ in range(CanGuardParams().mem_steps + 1):
        g.move(ACTION_STOP)
    assert 1 not in g.mem_pos


def test_memory_can_be_switched_off():
    g = CanGuard(CanGuardParams(memory=False))
    g.observe(*_percept(0, (0.15, -0.14)), 0.0, 0.0)
    assert g.filter(ACTION_TURN_RIGHT, *_percept(), False) == (ACTION_TURN_RIGHT, None)


def _walk(g, action, can, n=1):
    """Run the guard with the can (world = start robot frame) seen while in view; returns the executed actions."""
    from robot.target_memory import ego_motion, in_view
    out = []
    for _ in range(n):
        pos, vis = _percept()
        rel = can["rel"]
        if in_view(rel, 0.0, 0.0, 0.0, 0.11):
            pos[2], vis[2] = rel, 0.95
        g.observe(pos, vis, 0.0, 0.0)
        a, why = g.filter(action, pos, vis, False)
        out.append((a, why))
        can["rel"] = ego_motion(np.asarray(rel)[None], a)[0]
    return out


def test_detour_turns_away_then_walks_past_the_can_and_hands_back():
    """Live 2026-12-13: cans between robot and goal A; 'ahead' alone turned away, the FSM turned straight back (58x)."""
    g = CanGuard()
    can = {"rel": np.array([FRONT + 0.15, 0.03])}
    acts = _walk(g, ACTION_FORWARD, can, 30)            # the FSM keeps proposing FORWARD towards the goal
    whys = [w for _, w in acts]
    assert whys[0] == "ahead" and acts[0][0] == ACTION_TURN_RIGHT
    turns = [a for a, w in acts if w == "detour" and a == ACTION_TURN_RIGHT]
    fwd = [a for a, w in acts if w == "detour" and a == ACTION_FORWARD]
    assert 1 <= len(turns) <= 7 and len(fwd) >= 3
    assert ACTION_TURN_LEFT not in [a for a, _ in acts[:len(turns) + len(fwd) + 1]]     # no dithering
    assert None in whys and g.mode is None and "stuck" not in whys
    assert can["rel"][0] - FRONT < -0.10                   # the robot got past the can


def test_pusher_loop_gives_up_and_stops():
    """Live 2026-12-13: BACKWARD walked forward (broken servo), 'pusher' fired 67x in a row."""
    g = CanGuard()
    out = [g.filter(ACTION_TURN_LEFT, *_percept(2, (FRONT + 0.04, 0.0)), True) for _ in range(10)]
    assert [w for _, w in out[:6]] == ["pusher"] * 6
    assert out[-1] == (ACTION_STOP, "stuck") and g.filter(ACTION_FORWARD, *_percept(), False) == (ACTION_STOP, "stuck")


def test_head_moves_and_stop_are_never_replaced():
    g = CanGuard()
    for a in (ACTION_LOOK_HOME, ACTION_STOP):
        assert g.filter(a, *_percept(2, (FRONT + 0.04, 0.0)), True) == (a, None)
