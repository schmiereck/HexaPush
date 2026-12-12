"""can_guard: the home phase never walks into a can it sees ahead and never carries one home."""
import numpy as np

from robot.can_guard import CanGuard, CanGuardParams
from robot.target_memory import FRONT
from sim.safety_detector import (ACTION_ARC_LEFT, ACTION_ARC_RIGHT, ACTION_BACKWARD, ACTION_FORWARD, ACTION_STOP,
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
    act, _ = g.filter(ACTION_FORWARD, *_percept(2, (0.20, -0.04)), False)
    assert act == ACTION_TURN_LEFT


def test_foreign_can_in_pusher_backs_off():
    g = CanGuard()
    act, why = g.filter(ACTION_FORWARD, *_percept(), True)
    assert (act, why) == (ACTION_BACKWARD, "pusher")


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
    assert g.filter(ACTION_FORWARD, *_percept(), True) == (ACTION_FORWARD, None)
