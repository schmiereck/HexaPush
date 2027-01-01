"""Looking for a can from another place (ProveNet wiki/20 14.8)."""
import math

import numpy as np

from robot.language.geometry import TABLE_X, TABLE_Y
from robot.planner.command_stack import SEARCH_STEPS, CommandStack, goal_commands
from robot.planner.search_place import ROOM_CAN_M, ROOM_RAIL_M, hidden, next_place
from sim.percept_noise import LENS_X, visible
from tests.test_world_62 import env


def test_hidden_is_the_rule_of_the_simulator():
    rng, same, n = np.random.default_rng(2), 0, 0
    for _ in range(300):
        cans = rng.uniform((-0.7, -0.35), (0.7, 0.35), (4, 2))
        rel = np.vstack([cans, (9.0, 0.0), (9.0, 1.0)])
        pan = math.degrees(math.atan2(cans[0, 1], cans[0, 0]))
        if min(np.hypot(*cans.T)) < 0.2:
            continue
        eye = LENS_X * np.array([math.cos(math.radians(pan)), math.sin(math.radians(pan))])
        plain, seen = visible(rel, pan, cover=False)[0], visible(rel, pan)[0]
        if plain:
            n += 1
            same += bool(hidden(cans[:1], eye, cans[1:])[0]) == (not seen)
    assert n > 100 and same / n > 0.97


def test_the_next_place_shows_what_was_hidden():
    me, cans = (0.0, 0.0), np.array([(0.30, 0.0), (-0.3, 0.25)])
    target = np.array([(0.60, 0.0)])
    assert hidden(target, me, cans)[0]
    p = next_place(me, [me], cans)
    assert not hidden(target, p, cans)[0] and abs(p[0]) <= TABLE_X - ROOM_RAIL_M and abs(p[1]) <= TABLE_Y - ROOM_RAIL_M
    assert all(math.dist(p, c) > ROOM_CAN_M for c in cans)
    assert next_place(me, [me], []) is None


def stack_runs(places, seed, steps=160):
    e = env(tasks={"hidden": 1.0}, max_steps=steps)
    e.stack_args["search_places"] = places
    e.reset(seed)
    while not e.done:
        e.step(3)
    out = e.stack, e.reason, e.pose.copy(), e.t
    e.close()
    return out


def test_robot_goes_to_the_other_place_and_gives_up_after_the_last():
    walked = 0
    for seed in range(8):
        a, reason, _, t = stack_runs(0, seed)
        b, reason2, _, t2 = stack_runs(2, seed)
        assert not a.place_log and len(b.place_log) <= 2
        if reason == "FAILED not_found" and t <= SEARCH_STEPS + 1 and b.place_log:
            walked += 1
            assert t2 > t and len(b._looked) <= 3
    assert walked


def test_off_by_default():
    import inspect
    assert inspect.signature(CommandStack.__init__).parameters["search_places"].default == 0 and goal_commands(0)


def test_a_can_the_map_has_behind_another_one_is_looked_at_from_the_side():
    me, cans = (0.0, 0.0), np.array([(0.30, 0.0), (-0.3, 0.25), (0.0, -0.3)])
    spot = (0.58, 0.02)
    p = next_place(me, [me], cans, spot)
    assert hidden(np.array([spot]), me, cans)[0] and not hidden(np.array([spot]), p, cans)[0]
    assert next_place(me, [me], cans, (0.2, 0.3)) == next_place(me, [me], cans)        # in plain view from here, yet not seen: the map is wrong
