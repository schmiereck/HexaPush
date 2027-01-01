"""The training world for step 6.2 (ProveNet wiki/20 14.7): new scenes, gait, unknown things, the gentle teacher. All of it is off by default."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from robot.language.geometry import CAN_R
from robot.planner.contracts import E3aState
from robot.planner.rl_push import OBS_V2_DIM, put_things
from sim.hexapush_sim import MOTION_LIVE, MOTION_V7
from sim.percept_noise import PerceptNoise
from sim.rl_push_env_v2 import BESIDE_GOAL_M, NEW_TASKS, TASKS, RLPushEnvV2, _hidden, make_task
from tests.test_rl_push_env_v2 import noise_file


def env(**kw):
    return RLPushEnvV2(PerceptNoise(noise_file()), profile="robot_v5", **{"tasks": {"goal": 1.0}, "max_steps": 40, **kw})


def test_new_scenes_are_only_drawn_when_named():
    assert not set(NEW_TASKS) & set(TASKS)
    rng = np.random.default_rng(3)
    for _ in range(20):
        sc, commands, grab = make_task("second", rng)
        tc, x, y = sc["task"] // 2, *sc["cans"][sc["second"]]
        assert sc["second"] != tc and len(commands) == 2 and not grab and sc["scene_seed"] >= 100
        if "<in_front_of near _ <goal" in commands[1]:
            assert abs(y) <= 0.0601 and abs(x) > 0.55 and (x > 0) == bool(sc["task"] % 2)
    for _ in range(20):
        sc, _, _ = make_task("hidden", rng)
        assert _hidden(sc, sc["task"] // 2)


def test_beside_the_other_can_counts_up_to_14_cm():
    e = env(tasks={"second": 1.0})
    for seed in range(20):                                          # one that the robot has understood: it is carrying to the goal
        _, info = e.reset(seed)
        if "beside" in info and not e.done:
            break
    from robot.language.resolver import resolve
    from robot.language.world import WorldState
    w = WorldState(tuple(e.pose), {k: tuple(e.cans[k]) for k in range(4)})
    w.carried = e.tc
    o = resolve(f"<TRANSPORT _ <in_front_of near _ <goal _ {'AB'[e.tg]} _ _ _> _> _>", w, "planner")
    e._goal, e.only_grab, e._over = o.goal, False, True
    x, seen = float(o.target_xy[0]), {}
    for cm in (0, 8, 12, 16):
        e.cans[e.tc] = x, cm / 100
        seen[cm] = e._end(), e.true, e.info()["beside"]
    assert seen[0] == seen[8] == (e.rp.reached_bonus, True, True)
    assert seen[12] == (e.rp.beside_bonus, False, True) and seen[16] == (e.rp.false_end_penalty, False, False)
    e.close()


def test_the_reward_leads_beside_the_can_that_is_there():
    e = env(tasks={"second": 1.0})
    e.reset(1)
    o = SimpleNamespace(action="TRANSPORT", target_xy=(0.63, 0.0))
    e.stack.order, e.stack._anchor0 = o, {}
    for y, want in ((0.0, 0.08), (0.05, -0.03), (-0.05, 0.03), (0.06, -0.02)):
        e.cans[e.scene["second"]] = 0.66, y
        aim = e._aim()
        assert abs(abs(aim[1]) - abs(want)) < 1e-9 and abs(aim[1] - y) >= 0.0799 and abs(aim[1]) < BESIDE_GOAL_M
    e.close()


def test_gait_is_one_factor_per_episode():
    e = env(gait=(0.75, 1.10), gait_yaw=(-2.0, 2.0))
    got = []
    for seed in range(8):
        _, info = e.reset(seed)
        m = e.sim.cfg.motion
        got.append((info["gait"], m[1][2] / info["gait"]))
        assert 0.75 <= info["gait"] <= 1.10
        for a in (2, 3, 4, 5, 6):
            assert m[a] == pytest.approx(tuple(info["gait"] * v for v in MOTION_LIVE.get(a, MOTION_V7[a])))
        assert m[1][0] == pytest.approx(info["gait"] * MOTION_LIVE[1][0])
    assert np.ptp([g for g, _ in got]) > 0.1 and min(y for _, y in got) < 0 < max(y for _, y in got) and max(abs(y) for _, y in got) <= 2
    e.close()
    e = env()
    _, info = e.reset(0)
    assert e.sim.cfg.motion is MOTION_LIVE and not {"gait", "beside", "things_moved_cm"} & set(info)
    e.close()


def test_things_take_the_places_of_farther_cans_and_bring_no_mark():
    st = E3aState(pose_xy_yaw=np.array([0.1, 0.0, math.pi / 2]), pose_valid=True, cov_pose=np.eye(3), cans_world_xy=np.array([(0.1, 0.5), (0.1, 0.3), (0.5, 0.0), (-0.6, 0.0)]),
                  can_known=np.ones(4, bool), can_age_steps=np.array([0, 6, 0, 0]), head_pan_deg=0.0, goal_bearing_deg=(math.nan, math.nan), steps_since_goal_fix=0)
    obs = np.arange(OBS_V2_DIM, dtype=np.float32)
    assert put_things(obs, st, 0, (1,), []) is obs
    o = put_things(obs, st, 0, (1,), [(0.1, 0.2, CAN_R, 30), (0.1, -0.08, 0.09, 0)])
    assert o[12:16] == pytest.approx((-0.05, 0, 1, 0), abs=1e-6)                         # larger than a can and close: not nearer than 5 cm
    assert o[16:20] == pytest.approx((0.2, 0, 1, 0.5), abs=1e-6) and o[20:24] == pytest.approx((0.3, 0, 1, 0.1), abs=1e-6)
    assert o[39:42].tolist() == [0, 0, 1] and (o[:12] == obs[:12]).all() and (o[24:39] == obs[24:39]).all() and (o[42:] == obs[42:]).all()


def test_the_robot_sees_unknown_things_and_pushing_one_costs():
    e = env(foreign=(3, 3), see_things=True, max_steps=60)
    obs, info = e.reset(2)
    while not e.done and not e.things():
        obs, _, _, info = e.step(3)
    assert e.things() and all(min(math.dist(t[:2], xy) for xy in e.foreign_xy) < 0.2 for t in e.things())
    assert info["things_moved_cm"] == 0.0
    a = e.sim._foreign_adr(0)
    cost = []
    for push in (0.0, 0.05):
        step = e.sim.step

        def pushed(x, push=push):
            e.sim.data.qpos[a] += push
            return step(0)
        e.sim.step = pushed
        cost.append(e._move(0))
        e.sim.step = step
    assert cost[1] - cost[0] == pytest.approx(-0.05 * 6.0, abs=0.06) and e.info()["things_moved_cm"] > 3
    e.close()


def test_teacher_goes_round_what_has_no_mark_if_told_to():
    pytest.importorskip("torch")
    from sim.avoid_teacher import AvoidTeacher
    e = env(max_steps=60)
    for seed in range(20):                                          # until the robot knows where the target can is
        e.reset(seed)
        if not e.done and e.stack.order is not None and e.stack._now[0].can_known[e.tc]:
            break
    st, tc = e.stack._now[0], e.tc
    me, can = np.array(st.pose_xy_yaw[:2]), np.array(st.cans_world_xy[tc])
    thing = [(*(me + 0.5 * (can - me)), CAN_R, 0.0)]
    st.can_known[[k for k in range(4) if k != tc]] = False
    plain, gentle = AvoidTeacher(), AvoidTeacher(foreign=1.0, every=True)
    assert not plain.asked(e.stack) and not gentle.asked(e.stack) and gentle.asked(e.stack, thing)
    free, blocked = gentle.costs(e.stack), AvoidTeacher(foreign=1.0, every=True).costs(e.stack, None, thing)
    assert np.nanmin(blocked) > np.nanmin(free) and (gentle.costs(e.stack, None, thing) == pytest.approx(blocked, abs=1.0))
    e.close()
