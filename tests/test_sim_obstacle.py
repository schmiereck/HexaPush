"""sim_obstacle: scenes are deterministic, satisfy their family's constraints, and setup() reproduces them in the sim."""
import math

import numpy as np
import pytest

from bench.sim_obstacle import (
    ALL_FAMILIES, CAPTURE_FAMILIES, FAMILIES, FULL_FAMILIES, HOME_FAMILIES, PUSHER_X, _LocalE3a, _player,
    can_on_table, clear_of_robot, in_goal_zone, in_pusher, make_scene, robot_on_table, setup, to_robot,
)
from sim.hexapush_sim import CAN_R, TABLE_Y, HexaPushSim, SimConfig

N = 40


@pytest.mark.parametrize("family", FAMILIES)
def test_scenes_deterministic_and_valid(family):
    for e in range(N):
        sc = make_scene(family, 7, e)
        assert sc == make_scene(family, 7, e)
        assert sc["task"] == e % 8
        pose = sc["robot"]
        tc = sc["task"] // 2
        cans = {int(k): v for k, v in sc["cans"].items()}
        assert sorted(cans) == [0, 1, 2, 3]
        assert robot_on_table(pose)
        for k, p in cans.items():
            assert can_on_table(p, 0.0)
            assert not in_goal_zone(p)
            for j, q in cans.items():
                if j < k:
                    assert math.hypot(p[0] - q[0], p[1] - q[1]) > 2 * CAN_R
        t = cans[tc]
        rel = to_robot(pose, t)
        if family in CAPTURE_FAMILIES:
            assert not in_pusher(pose, t)
            assert all(clear_of_robot(pose, p) for p in cans.values())
        else:
            assert rel == pytest.approx((PUSHER_X, 0.0), abs=1e-3)
            assert math.hypot(*t) >= 0.15
        for k in set(cans) - {tc} - set(sc["blockers"]):
            # home_scatter follows the live placement rule (>= 0.20 m between cans and robot)
            assert math.hypot(cans[k][0] - pose[0], cans[k][1] - pose[1]) >= (0.20 if family == "home_scatter" else 0.25)
        if family == "corridor":
            assert len(sc["blockers"]) == 1 + (e // 8) % 2 and tc not in sc["blockers"]
            for k in sc["blockers"]:
                b = to_robot(pose, cans[k])
                assert 0 < b[0] < math.hypot(*rel)            # between robot and target
        if family == "leg":
            assert sc["side"] == ("left" if (e // 8) % 2 == 0 else "right")
            ang = math.degrees(math.atan2(rel[1], rel[0]))
            assert 18 <= abs(ang) <= 40 and (ang > 0) == (sc["side"] == "left")
        if family == "rail":
            assert TABLE_Y - CAN_R - abs(t[1]) <= 0.02 + 1e-4


def test_families_differ_and_seeds_differ():
    assert make_scene("leg", 7, 0) != make_scene("leg", 11, 0)
    assert make_scene("leg", 7, 0)["robot"] != make_scene("rail", 7, 0)["robot"]


@pytest.mark.parametrize("family", ["corridor", "leg", "home_own"])
def test_setup_reproduces_scene(family):
    sc = make_scene(family, 7, 3)
    sim = HexaPushSim(SimConfig(), seed=1)
    try:
        obs = setup(sim, sc)
        assert obs["task_id"] == sc["task"]
        x, y, yaw = sim.robot_pose()
        assert (x, y) == pytest.approx(sc["robot"][:2], abs=0.01)
        assert math.cos(yaw - sc["robot"][2]) > math.cos(math.radians(3))
        got = sim.cans_xyz()
        for k, (cx, cy) in sc["cans"].items():
            assert got[int(k), :2] == pytest.approx((cx, cy), abs=0.01)
            assert got[int(k), 2] > 0.03                   # upright on the table
        tc = sc["task"] // 2
        assert bool(sim.can_in_pusher()[tc]) == (family in HOME_FAMILIES)
        for b in range(sim.model.nbody):                    # distractors are off the table
            if sim.model.body(b).name.startswith(("dis_", "xcan_")):
                assert sim.data.xpos[b][2] < -0.3
    finally:
        sim.close()


def test_leg_scene_forward_shoves_target_outside_pusher():
    """Sanity of the touch measure: walking straight at a leg scene moves the can without capturing it."""
    sc = next(s for s in (make_scene("leg", 7, e) for e in range(80))
              if abs(math.atan2(*to_robot(s["robot"], s["cans"][s["task"] // 2])[::-1])) < math.radians(30)
              and math.hypot(*to_robot(s["robot"], s["cans"][s["task"] // 2])) < 0.24)
    tc = sc["task"] // 2
    sim = HexaPushSim(SimConfig(), seed=2)
    try:
        setup(sim, sc)
        c0 = sim.cans_xyz()[tc, :2].copy()
        for _ in range(4):
            sim.step(1)
        assert np.hypot(*(sim.cans_xyz()[tc, :2] - c0)) > 0.01
        assert not sim.can_in_pusher()[tc]
    finally:
        sim.close()


def test_full_trip_scenes_start_at_home_and_are_deterministic():
    assert "full_trip" in FULL_FAMILIES and "full_trip" in ALL_FAMILIES and "full_trip" not in FAMILIES
    for e in range(20):
        sc = make_scene("full_trip", 7, e)
        assert sc == make_scene("full_trip", 7, e)
        tg = sc["task"] % 2
        assert sc["robot"][:2] == [0.0, 0.0]
        assert math.cos(sc["robot"][2] - (0.0 if tg == 0 else math.pi)) > 0.999
        cans = {int(k): v for k, v in sc["cans"].items()}
        assert sorted(cans) == [0, 1, 2, 3]
        for k, p in cans.items():
            assert math.hypot(*p) >= 0.25 and can_on_table(p, 0.0) and not in_goal_zone(p)
            assert clear_of_robot(sc["robot"], p)


def test_local_e3a_adapter_tracks_prev_action_and_pan_gate():
    """_LocalE3a forwards (prev_action, cycles) on the next observe and gates goal-fix counting on |pan| < 7.5."""
    calls = []

    class _FakeE3a:
        def step(self, inp):
            calls.append(inp)
            return {
                "pose_xy_yaw": np.array([0.1, -0.05, 0.2], np.float32),
                "pose_valid": True,
                "cov_pose": np.eye(3, dtype=np.float32) * 1e-3,
                "cans_world_xy": np.array([[0.3, 0.1], [np.nan, np.nan], [-0.3, 0.1], [0.4, -0.2]], np.float32),
                "can_age_steps": np.array([0, -1, 2, 0], np.int32),
            }

    ad = _LocalE3a(_FakeE3a(), pan_max=7.5)
    pos, vis = np.zeros((6, 2)), np.array([0, 0, 0, 0, 0.9, 0.0])
    ad.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert calls[-1]["prev_action_id"] == 13 and calls[-1]["prev_amount_cycles"] == 0.0
    assert ad.pose_valid and ad.fixes == 1 and list(ad.cans_known()) == [True, False, True, True]
    ad.move(1, 1.0)
    ad.observe(pos, vis, pan=15.0, tilt=-3.0)               # panned: E3a still runs, fixes does not increment
    assert calls[-1]["prev_action_id"] == 1 and calls[-1]["prev_amount_cycles"] == 1.0 and ad.fixes == 1


def test_stack_h1_player_name_parses_without_netresearch():
    gt, ctl = _player("stack_h1")
    assert not gt and ctl.variant == "_h1"
    gt2, ctl2 = _player("stackgt_b1")
    assert gt2 and ctl2.variant == "_b1"


def test_push_goal_family_matches_full_trip_scenes():
    assert "push_goal" in FULL_FAMILIES and "push_goal" in ALL_FAMILIES and "push_goal" not in FAMILIES
    for e in range(8):
        s_ft = make_scene("full_trip", 11, e)
        s_pg = make_scene("push_goal", 11, e)
        assert s_pg["robot"] == s_ft["robot"] and s_pg["cans"] == s_ft["cans"] and s_pg["task"] == s_ft["task"]


def test_push_cross_places_target_in_opposite_table_half():
    assert "push_cross" in FULL_FAMILIES and "push_cross" in ALL_FAMILIES
    for e in range(16):
        sc = make_scene("push_cross", 11, e)
        tc, tg = sc["task"] // 2, sc["task"] % 2
        gx = -0.75 if tg == 0 else 0.75
        cx, cy = sc["cans"][tc]
        assert math.hypot(cx - gx, cy) >= 0.90
        assert sc["robot"][:2] == [0.0, 0.0]


def test_worker_init_failure_reaches_parent_instead_of_respawning_forever():
    """A raising Pool initializer makes Pool respawn the worker endlessly and pool.map() hang (a sim eval ran for four
    days and ignored Ctrl+C). _init_worker stores the error; _run_job raises it so evaluate() fails fast."""
    from multiprocessing import Pool

    from bench.sim_obstacle import _init_worker, _pool_map, _run_job
    bad = (None, 0, "not-an-int", "/nonexistent")  # torch.set_num_threads("not-an-int") raises (or torch is missing)
    with Pool(1, initializer=_init_worker, initargs=bad) as pool:
        with pytest.raises(RuntimeError, match="worker init failed"):
            _pool_map(pool, _run_job, [None])


def test_pool_map_polls_and_keeps_order():
    from multiprocessing import Pool

    from bench.sim_obstacle import _pool_map
    with Pool(2) as pool:
        assert _pool_map(pool, abs, [-3, 1, -2], poll_s=0.05) == [3, 1, 2]
