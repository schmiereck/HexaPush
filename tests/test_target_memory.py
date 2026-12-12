import math

import numpy as np
import pytest

from robot.target_memory import FRONT, ObjectMemory, code_v0, ego_motion, in_view


def _percept(target_xy=None, k=1):
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    if target_xy is not None:
        pos[k], vis[k] = target_xy, 0.9
    return pos, vis


def test_code_v0_bits():
    pos, vis = _percept((0.40, 0.05), k=1)
    c = code_v0(pos, vis, 0.0, 1, 0)
    assert c & 1 == 1
    assert (c >> 1) & 7 == 4          # slightly left of ahead
    assert (c >> 4) & 3 == 2          # 0.30 <= d < 0.60
    assert (c >> 10) & 3 == 0
    assert code_v0(*_percept(), 30.0, 1, 0) == 1 << 10


def test_code_v0_matches_netresearch():
    hc = pytest.importorskip("netresearch.hexa_code")
    rng = np.random.default_rng(0)
    for _ in range(300):
        pos = rng.uniform(-1, 1, (6, 2))
        vis = rng.uniform(0, 1, 6)
        pan, task = float(rng.uniform(-70, 70)), int(rng.integers(8))
        assert code_v0(pos, vis, pan, task // 2, task % 2) == hc.code_v0(pos, vis, pan, task // 2, task % 2)


def test_ego_motion_forward_and_turn():
    p = np.array([[0.50, 0.0]])
    assert ego_motion(p, 1)[0, 0] == pytest.approx(0.47, abs=0.002)
    q = ego_motion(p, 3)                 # turning left: an object ahead ends up to the right
    assert q[0, 1] < 0 and math.hypot(*q[0]) == pytest.approx(0.5)


def test_single_frame_passes_through_but_is_not_held():
    m = ObjectMemory()
    m.observe(*_percept((0.10 + FRONT, 0.0)), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 1            # reported at once, as without memory (live d06)
    m.observe(*_percept(), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 0            # one sighting is not enough to hold it


def test_far_sightings_with_jumping_range_confirm_each_other():
    m = ObjectMemory()                           # live d06: can at 0.85 m read as 0.24 / 0.44 / 0.65 m, bearing steady
    for r in (0.24, 0.44, 0.65):
        m.observe(*_percept((r, 0.02)), 0.0, 0.0)
    assert m.held[1]
    m.observe(*_percept(), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 1


def test_flicker_is_bridged_and_repeated_misses_switch_off():
    m = ObjectMemory()
    for _ in range(3):
        m.observe(*_percept((0.45, 0.0)), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 1
    m.observe(*_percept(), 0.0, 0.0)            # one missed frame while in view
    assert m.code(0.0, 1, 0) & 1 == 1
    for _ in range(12):
        m.observe(*_percept(), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 0


def test_out_of_view_is_remembered_and_moves_with_the_robot():
    m = ObjectMemory()
    for _ in range(3):
        m.observe(*_percept((0.45, 0.0)), 0.0, 0.0)
    for _ in range(3):                           # turn left 3 x 14.9 deg: target leaves the image to the right
        m.move(3)
        m.observe(*_percept(), 0.0, 0.0)
    c = m.code(0.0, 1, 0)
    assert c & 1 == 1
    assert (c >> 1) & 7 in (2, 3)               # remembered to the right
    for _ in range(3):                           # 90 deg off: the FSM would arc away, so 'not visible' (search)
        m.move(3)
        m.observe(*_percept(), 0.0, 0.0)
    assert m.code(0.0, 1, 0) & 1 == 0
    assert m.held[1]


def test_can_in_pusher_rides_along():
    m = ObjectMemory()
    for _ in range(3):
        m.observe(*_percept((FRONT + 0.05, 0.0)), 0.0, -9.93)
    before = m.pos[1].copy()
    m.move(1)
    assert m.pos[1] == pytest.approx(before, abs=0.005)


def test_green_is_held_after_more_sightings_than_red():
    red, green = ObjectMemory(), ObjectMemory()
    for _ in range(2):
        red.observe(*_percept((0.45, 0.0), k=0), 0.0, 0.0)
        green.observe(*_percept((0.45, 0.0), k=1), 0.0, 0.0)
    assert red.held[0] and not green.held[1]
    green.observe(*_percept((0.45, 0.0), k=1), 0.0, 0.0)
    assert green.held[1]


def test_with_range_keeps_bearing_and_takes_distance():
    from robot.target_memory import with_range
    pos = np.array([[0.3, 0.3], [0.5, 0.0], [0.0, 0.0], [0.4, -0.3], [1.0, 0.0], [0.2, 0.1]])
    dist = np.array([0.848528, 0.9, 0.7, np.nan, 1.2, -1.0])
    out = with_range(pos, dist)
    assert np.allclose(out[0], [0.6, 0.6], atol=1e-4)          # bearing 45 deg kept, range doubled
    assert np.allclose(out[1], [0.9, 0.0])
    assert np.allclose(out[2], [0.0, 0.0])                     # no bearing -> unchanged
    assert np.allclose(out[3], pos[3])                         # no distance -> unchanged
    assert np.allclose(out[4], [1.2, 0.0])
    assert np.allclose(out[5], pos[5])                         # invalid distance -> unchanged
    assert np.allclose(pos[0], [0.3, 0.3])                     # input not modified


def test_code_h0_bits_match_hexa_home_layout():
    from robot.target_memory import code_h0
    pos = np.zeros((6, 2))
    vis = np.zeros(6)
    pos[4] = [0.5, 0.0]      # goal A ahead, 0.5 m -> sector 4, bin 1
    pos[5] = [-1.0, 0.01]    # goal B behind, 1.0 m -> sector 7, bin 3
    vis[4] = vis[5] = 0.9
    c = code_h0(pos, vis, 0)
    assert c & 1 and (c >> 1) & 7 == 4 and (c >> 4) & 3 == 1
    assert (c >> 6) & 1 and (c >> 7) & 7 == 7 and (c >> 10) & 3 == 3
    assert code_h0(pos, vis, 1) == ((c >> 6) | ((c & 0x3F) << 6))   # task goal 1 swaps A and B
    vis[4] = 0.2
    assert code_h0(pos, vis, 0) & 0x3F == 0


def _two(target_xy, other_xy, p_target=0.9, p_other=0.0, k=3, j=2):
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[k], vis[k] = target_xy, p_target
    pos[j], vis[j] = other_xy, p_other
    return pos, vis


def _held_target(m, xy=(0.35, -0.06)):
    for _ in range(5):
        m.observe(*_two(xy, (0.0, 0.0)), 0.0, 0.0)
    assert m.held[3] and m.code(0.0, 3, 1) & 1 == 1


def test_held_target_gives_way_to_another_can_seen_on_its_spot():
    """Live d14 task 7: yellow left the image to the side, the memory held it ahead, blue was seen 7 cm away."""
    m = ObjectMemory()
    _held_target(m)
    m.observe(*_two((0.0, 0.0), (0.33, -0.01), p_target=0.06, p_other=0.99), 0.0, 0.0)
    assert not m.held[3]
    assert m.code(0.0, 3, 1) & 1 == 0            # FSM gets 'target not visible' and searches again
    assert m.code(0.0, 2, 1) & 1 == 1            # the blue can itself is still reported


def test_unclear_other_sighting_does_not_drop_the_target():
    """Live d10 task 6: the true yellow target was read as green with p 0.5-0.76 for a few frames."""
    m = ObjectMemory()
    _held_target(m)
    m.observe(*_two((0.0, 0.0), (0.34, -0.05), p_target=0.1, p_other=0.75, j=1), 0.0, 0.0)
    assert m.held[3] and m.code(0.0, 3, 1) & 1 == 1


def test_other_can_away_from_the_target_does_not_drop_it():
    m = ObjectMemory()
    _held_target(m)
    m.observe(*_two((0.0, 0.0), (0.33, 0.20), p_target=0.06, p_other=0.99), 0.0, 0.0)
    assert m.held[3] and m.code(0.0, 3, 1) & 1 == 1


def test_clash_rule_can_be_switched_off():
    from robot.target_memory import MemoryParams

    m = ObjectMemory(MemoryParams(clash_m=0.0))
    _held_target(m)
    m.observe(*_two((0.0, 0.0), (0.33, -0.01), p_target=0.06, p_other=0.99), 0.0, 0.0)
    assert m.held[3]
