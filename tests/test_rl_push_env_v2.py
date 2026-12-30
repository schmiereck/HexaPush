import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robot.planner.rl_push import OBS_V2_DIM
from robot.profile import capture_params, live_defaults
from sim.hexapush_sim import MOTION_LIVE, MOTION_V7, HexaPushSim, SimConfig
from sim.percept_noise import CAN_CLASSES, COLORS, GOAL_CLASSES, PerceptNoise, visible
from sim.rl_push_env_v2 import TASKS, RewardParamsV2, RLPushEnvV2, VecRLPushEnvV2, _target_xy, make_task


def noise_file(p=1.0, vote=1.0, scale=1.0) -> dict:
    """An error model with known numbers: everything in view is seen with p, the pusher says so with `vote`."""
    row = dict(p_seen=p, p_seen_after_seen=p, p_seen_after_missed=p, range=dict(ratio=1.0, sd=0.01, rho=0.5, run_sd=0.005),
               bearing_deg=dict(scale=scale, bias=0.0, sd=0.5, p_gross=0.0, sd_gross=1.0, rho=0.5, run_bias_sd=0.1))
    none = dict(p=0.0, p_after_false=0.0, p_after_none=0.0, reported_bearing_deg_q10_50_90=[-20, 0, 20], reported_range_m_q10_50_90=[0.2, 0.5, 0.9])
    chain = lambda v: dict(start=[1 - v, 0, 0, 0, 0, v], matrix=[[1 - v, 0, 0, 0, 0, v]] * 6, dist_le1=1.0)
    goals = {w: {**{c: row for c in GOAL_CLASSES}, "false": {"A": none, "B": none}} for w in ("no_can", "with_can")}
    cans = {"in_pusher": row, **{c: row for c in CAN_CLASSES}, "14-27 by colour": {c: row for c in COLORS},
            "false": {"pusher empty": none, "another can in the pusher": none}, "lying red": {"in_pusher": row, "beside, in view": row}}
    cip = {c: dict(standing=chain(vote), lying=chain(vote), near=chain(0.0), empty=chain(0.0), other=chain(0.0)) for c in COLORS}
    return dict(schema="HexaObsV2Noise test", made_with={}, cans=cans, goals=goals, cip=cip)


def episode(d, seed=0, **kw):
    return PerceptNoise(d).episode(np.random.default_rng(seed), capture_params(live_defaults("robot_v3")), **kw)


REL = np.array([[0.40, 0.05], [0.8, 0.3], [-0.4, 0.0], [0.6, -0.15], [-0.9, 0.0], [1.0, 0.1]])
NONE = np.zeros(4, bool)


def test_what_is_in_the_picture():
    assert visible(REL, 0.0).tolist() == [True, True, False, True, False, True]
    behind = REL.copy()
    behind[1] = [0.8, 0.1]                                  # exactly behind can 0
    assert not visible(behind, 0.0)[1]
    assert not visible(REL, 60.0)[3]


def test_sightings_carry_the_measured_error():
    e = episode(noise_file(p=0.6, scale=0.8), carrying_scale=None)
    seen, err = [], []
    for _ in range(4000):
        pos, vis, b = e.sight(REL, NONE, NONE, 0.0)
        seen.append(vis)
        if vis[3]:
            err.append((b[3], math.hypot(*pos[3])))
    s = np.mean(seen, 0)
    assert np.allclose(s[[0, 1, 3, 5]], 0.6, atol=0.03) and not s[[2, 4]].any()
    true = math.degrees(math.atan2(-0.15, 0.6))
    assert np.mean(err, 0) == pytest.approx([0.8 * true, math.hypot(0.6, 0.15)], abs=0.2)


def test_carrying_scale_replaces_the_measured_one_only_for_goals_and_only_with_a_can():
    e = episode(noise_file(scale=0.8), carrying_scale=0.5)
    true, can = math.degrees(math.atan2(0.1, 1.0)), math.degrees(math.atan2(-0.15, 0.6))
    held = np.array([True, False, False, False])
    free, full = (np.mean([e.sight(REL, h, NONE, 0.0)[2] for _ in range(300)], 0) for h in (NONE, held))
    assert free[5] == pytest.approx(0.8 * true, abs=0.3) and full[5] == pytest.approx(0.5 * true, abs=0.3)
    assert full[3] == pytest.approx(0.8 * can, abs=0.3)


def test_pusher_chain_and_turned_head():
    held = np.array([True, False, False, False])
    e = episode(noise_file(vote=0.7))
    px = [e.pusher(0, 0.135, held, NONE, 0.0) for _ in range(2000)]
    assert np.mean([p[0] for p in px]) == pytest.approx(0.7, abs=0.04)
    assert all(h[0] > 0.5 and d == 1 for p, h, d in px if p) and not any(e.pusher(0, 0.135, held, NONE, 30.0)[0] for _ in range(20))
    assert not any(e.pusher(1, 0.5, held, NONE, 0.0)[0] for _ in range(50))         # another can in the pusher


def test_a_value_that_was_not_measured_comes_from_the_next_class():
    d = noise_file()
    d["goals"] = {**d["goals"], "no_can": {**d["goals"]["no_can"], ">100": {"p_seen": 0.5, "p_seen_after_seen": 0.8}}}
    w = PerceptNoise(d).goal[0][3]
    assert w.scale == 1.0 and w.p == 0.5 and w.missed == pytest.approx(0.2)          # 0.5 = 0.5 * 0.8 + 0.5 * 0.2


@pytest.mark.parametrize("kind", list(TASKS))
def test_tasks_can_be_done(kind):
    rng = np.random.default_rng(5)
    for _ in range(15):
        sc, commands, only_grab = make_task(kind, rng)
        assert sc["scene_seed"] >= 100 and len(sc["cans"]) == 4 and commands[0].startswith("<GRAB ")
        assert only_grab == (kind == "grab") and (len(commands) == 2 or only_grab)
        if kind == "rail":
            x, y = sc["cans"][sc["task"] // 2]
            assert 0.039 <= min(0.75 - abs(x), 0.40 - abs(y)) <= 0.101
        if kind == "avoid":
            assert all(c.split("<can ")[-1].count("_") == 3 for c in commands)


def test_the_can_to_avoid_lies_by_the_way_to_the_real_target():
    rng, elsewhere = np.random.default_rng(7), 0
    for _ in range(60):
        sc, commands, _ = make_task("avoid", rng)
        tc = sc["task"] // 2
        k = next(k for k in range(4) if f"<can {COLORS[k]} _ _ _>" in commands[1][-24:])
        to = commands[1][len("<TRANSPORT _ "):commands[1].rindex(" <can ")]
        end, at, c = _target_xy(sc, tc, to), np.array(sc["cans"][tc]), np.array(sc["cans"][k])
        elsewhere += "goal _ " not in to or not to.startswith("<in_front_of near _ <goal")
        assert COLORS[k] not in to
        off = []
        for p, q in ((np.zeros(2), at), (at, end)):
            u = (q - p) / math.hypot(*(q - p))
            along, side = float(u @ (c - p)) / math.hypot(*(q - p)), abs(float(u[0] * (c - p)[1] - u[1] * (c - p)[0]))
            off.append(0.34 < along < 0.71 and side < 0.101)
        assert any(off)
    assert elsewhere >= 5


def test_self_alarm_is_off_as_in_the_profile():
    for mode in (None, "ask"):
        env = RLPushEnvV2(noise_file(), **({} if mode is None else {"lost_alarm": mode}))
        env.reset(3)
        assert env.stack.lost_alarm == mode
        env.close()


def drive(env, seed):
    """Straight to the can and to the target, from the obs alone."""
    obs, info = env.reset(seed)
    total, last = 0.0, obs
    while not env.done:
        assert obs.shape == (OBS_V2_DIM,) and np.isfinite(obs).all() and info["legal_mask"].shape == (7,)
        s, c = (obs[10], obs[11]) if obs[37] else (obs[3], obs[4])
        b = math.degrees(math.atan2(s, c)) if obs[5] or obs[37] else 90.0
        a = (3 if b > 0 else 4) if abs(b) > 12 else 5 if b > 4 else 6 if b < -4 else 1
        last = obs
        obs, r, done, info = env.step(a)
        total += r
    return total, info, last


def test_episode_ends_by_the_robots_own_check_and_pays_for_the_truth():
    env = RLPushEnvV2(noise_file(), tasks={"goal": 1.0}, carrying_scale=(1.0, 1.0), gyro_p=1.0, slip_p=0.0, lying_p=0.0)
    out = [drive(env, s) for s in range(4)]
    good = [(r, i) for r, i, _ in out if i["alone"]]
    assert good, [i["reason"] for _, i, _ in out]           # a very simple driver
    for r, i in good:
        assert i["reason"] == "DONE" and r > RewardParamsV2().reached_bonus and i["log"][-1].startswith("<DONE ")
    with pytest.raises(RuntimeError):
        env.step(1)
    again = drive(env, 0)
    assert again[0] == out[0][0] and again[1]["steps"] == out[0][1]["steps"]            # same seed, same episode
    env.close()


def test_grab_alone_ends_with_the_can_in_the_pusher():
    env = RLPushEnvV2(noise_file(), tasks={"grab": 1.0}, carrying_scale=None, slip_p=0.0, lying_p=0.0)
    out = [drive(env, s) for s in range(4)]
    assert sum(i["alone"] for _, i, _ in out) >= 2 and all(o[37] == 0 for _, _, o in out)
    env.close()


def test_false_done_costs_and_the_capture_pays_once():
    env = RLPushEnvV2(noise_file(), tasks={"goal": 1.0}, slip_p=0.0, lying_p=0.0)
    env.reset(0)
    env._goal, env._over = None, True
    assert env._end() == RewardParamsV2().false_end_penalty and env.reason == "DONE" and not env.info()["alone"]

    env.reset(0)
    env.captured, rp = True, env.rp
    held, truth = np.arange(4) == env.tc, env._truth
    env._truth = lambda: (truth(), setattr(env, "held", held))
    env.had = False
    assert env._move(0) == pytest.approx(rp.step_penalty + rp.stop_penalty, abs=0.02)    # caught again: nothing for it
    env.close()


def test_the_trained_answer_goes_through_the_same_stack():
    """step(a) from outside and the same net inside the stack give the same run, step by step."""
    class Net:
        obs_dim = OBS_V2_DIM

        def act_greedy(self, obs, mask=None):
            s, c = (obs[10], obs[11]) if obs[37] else (obs[3], obs[4])
            b = math.degrees(math.atan2(s, c)) if obs[5] or obs[37] else -90.0
            return (3 if b > 0 else 4) if abs(b) > 12 else 1

    d, kw = noise_file(p=0.8, vote=0.8), dict(slip_p=0.0, lying_p=0.0, tasks={"goal": 0.5, "point": 0.5})
    inside, outside = RLPushEnvV2(d, net=Net(), **kw), RLPushEnvV2(d, **kw)
    for seed in (1, 2, 3):                                  # 2 is over before the net is asked at all
        a = inside.rollout(seed)
        obs, b = outside.reset(seed)
        while not outside.done:
            obs, _, _, b = outside.step(Net().act_greedy(obs))
        assert (a["steps"], a["reason"], a["log"]) == (b["steps"], b["reason"], b["log"])
        assert np.array_equal(inside.cans, outside.cans) and np.array_equal(inside.stack.pf.pose, outside.stack.pf.pose)
    inside.close(), outside.close()


def test_last_obs_is_kept_when_only_the_time_is_over():
    env, rng, seen = VecRLPushEnvV2(2, noise_file(p=0.8, vote=0.8), base_seed=5, max_steps=25), np.random.default_rng(0), {True: 0, False: 0}
    env.reset()
    for _ in range(400):
        for i in env.step(rng.integers(0, 7, 2))[3]:
            if "terminal_obs" in i:
                assert i["truncated"] == (i["reason"] == "time") == bool(np.any(i["terminal_obs"]))
                seen[i["truncated"]] += 1
        if seen[True] >= 6 and seen[False] >= 1:
            break
    assert seen[True] >= 6 and seen[False] >= 1
    env.close()


@pytest.mark.parametrize("which", ["target", "foreign"])
def test_a_can_off_the_table_ends_the_episode(which):
    env = RLPushEnvV2(noise_file(), tasks={"goal": 1.0}, lying_p=0.0)
    env.reset(seed=3)
    k = env.tc if which == "target" else (env.tc + 1) % 4
    a = env.sim.can_adr[k]
    env.sim.data.qpos[a:a + 3] = [0.0, 3.0, -0.3]               # far beyond the edge and falling
    obs, r, done, info = env.step(1)
    assert done and info["reason"] == "off_table" and not info["truncated"] and not info["true"] and not info["alone"]
    assert not obs.any()
    start = env.cans0[k]                                        # the way counts up to the edge only
    edge = np.array([0.0, 0.40])
    assert np.allclose(env.cans[k], edge, atol=0.001) and info["foreign_moved_cm"] <= 100 * math.hypot(*(edge - start)) + 1
    assert abs(r + 1.0) <= 7.0 * math.hypot(*(edge - start)) + 0.3
    with pytest.raises(RuntimeError):
        env.step(1)
    env.reset(seed=3)
    assert not env.done
    env.close()


def test_vector_env_starts_anew():
    env = VecRLPushEnvV2(2, noise_file(), base_seed=3, max_steps=4)
    obs, infos = env.reset()
    assert obs.shape == (2, OBS_V2_DIM) and len(infos) == 2
    ended = 0
    for _ in range(6):
        obs, rew, done, infos = env.step([1, 0])
        ended += int(done.sum())
        assert all(("terminal_obs" in i) == bool(d) for i, d in zip(infos, done)) and np.isfinite(obs).all()
    assert ended >= 2
    env.close()


def test_live_gait_is_only_used_when_asked_for():
    turn = {}
    for m in (None, MOTION_LIVE):
        sim = HexaPushSim(SimConfig(spec="sim_s1_v7", render=False, max_steps=99, motion=m), seed=1)
        sim.reset(0)
        yaw = []
        for _ in range(12):
            a = sim.robot_pose()[2]
            sim.step(3)
            yaw.append(math.degrees(math.remainder(sim.robot_pose()[2] - a, math.tau)))
        turn[m is None] = np.mean(yaw)
        sim.close()
    assert turn[False] - turn[True] == pytest.approx(MOTION_LIVE[3][2] - MOTION_V7[3][2], abs=0.05)


def test_one_of_several_error_files_is_drawn_for_every_episode_with_its_own_pixel_rule():
    head_alone = noise_file()
    head_alone["cip"]["head_needs_pixel"] = False
    env = RLPushEnvV2([(noise_file(), 1), (head_alone, 3)], slip_p=0.0, lying_p=0.0)
    seen = []
    for seed in range(40):
        i = env.reset(seed)[1]["noise"]
        assert env.percept.m is env.noises[i]
        assert env.vote.p.head_needs_pixel is (i == 0) and bool(env.percept.votes[3][2]) is (i == 1)      # yellow, head alone
        assert not env.percept.votes[3][1]
        seen.append(i)
    env.close()
    assert 0.55 < np.mean(seen) < 0.92
    with pytest.raises(ValueError):
        RLPushEnvV2([(noise_file(), 0.0)])
    vec = VecRLPushEnvV2(2, [(noise_file(), 1), (head_alone, 1)], slip_p=0.0, lying_p=0.0)
    assert vec.envs[0].noises[1] is vec.envs[1].noises[1]                   # loaded once
    vec.close()


def test_a_list_with_one_file_changes_nothing():
    a, b = (RLPushEnvV2(n, slip_p=0.0, lying_p=0.0) for n in (noise_file(p=0.8, vote=0.8), [(noise_file(p=0.8, vote=0.8), 0.3)]))
    (x, ix), (y, iy) = a.reset(4), b.reset(4)
    a.close(), b.close()
    assert np.array_equal(x, y) and ix["noise"] == iy["noise"] == 0 and ix["steps"] == iy["steps"]


RESULTS = Path.home() / "Projekte" / "NetResearch" / "results"


@pytest.mark.parametrize("name, needs, live", [("obsv2_noise_v0.json", True, (0.942, 0.655, 0.923, 0.136)),
                                               ("obsv2_noise_v1.json", False, (0.979, 0.858, 0.961, 0.637))])
def test_measured_file_gives_the_live_share_of_votes(name, needs, live):
    if not (RESULTS / name).exists():
        pytest.skip("no NetResearch")
    m, held = PerceptNoise(RESULTS / name), np.arange(4)[None] == np.arange(4)[:, None]
    assert m.head_needs_pixel is needs
    rule = replace(capture_params(live_defaults("robot_v3")), head_needs_pixel=needs)
    for k, share in enumerate(live):
        v = []
        for s in range(60):
            e = m.episode(np.random.default_rng(s), rule)
            for _ in range(40):
                e.pusher(k, 0.135, held[k], NONE, 0.0)
                v.append(e.votes[k][e.state])
        assert np.mean(v) == pytest.approx(share, abs=0.05), COLORS[k]


def two_levels(view=(0.2, 0.3, 0.5), edge=(0.6, 0.1, 0.3), away=(0.9, 0.06, 0.04), near_true=(1.0, 1.0), turn=((0.0, 0.0), (0.0, 0.0))) -> dict:
    """The error model with goals in two levels; without memory from step to step."""
    d, chain = noise_file(), lambda v: dict(start=list(v), matrix=[list(v)] * 3)
    for g in d["goals"].values():
        for c in GOAL_CLASSES:
            g[c] = {**g[c], "levels": chain(view)}
        g["false"] = {**{k: {**g["false"][k], "levels": chain(away)} for k in "AB"},
                      "edge": dict(max_bearing_deg=45.0, levels=chain(edge), near_true=list(near_true),
                                   error=dict(toward_middle_deg=10.0, bearing_sd_deg=1.0, range_ratio=1.1, range_sd=0.01))}
    d["turn_pictures"] = dict(start_valid=0.5, matrix=[[0.5, 0.5], [0.5, 0.5]], at=[0, 1], error_deg=dict(invalid=list(turn[0]), valid=list(turn[1])),
                              filter_turn_sd_deg=dict(valid=1.5, invalid=6.0))
    return d


def test_goals_are_seen_unsure_or_sure():
    """Goal A behind the robot, B in view, then B just beyond the edge of the picture: the true board, too close to the middle."""
    shares = lambda v: [np.mean(np.isclose(v, x)) for x in (0.0, 0.7, 0.95)]
    e = episode(two_levels())
    v = np.array([e.sight(REL, NONE, NONE, 0.0)[1] for _ in range(4000)])
    assert shares(v[:, 5]) == pytest.approx([0.2, 0.3, 0.5], abs=0.03) and shares(v[:, 4]) == pytest.approx([0.9, 0.06, 0.04], abs=0.02)
    assert v[:, 0].all()                                    # cans as before
    for side in (1, -1):
        rel = REL.copy()
        rel[5] = 0.8 * math.cos(math.radians(42)), side * 0.8 * math.sin(math.radians(42))
        assert not visible(rel, 0.0)[5]
        out = [e.sight(rel, NONE, NONE, 0.0) for _ in range(3000)]
        assert shares(np.array([o[1][5] for o in out])) == pytest.approx([0.6, 0.1, 0.3], abs=0.03)
        got = np.array([(o[2][5], math.hypot(*o[0][5])) for o in out if o[1][5]])
        assert got.mean(0) == pytest.approx([side * 32.0, 0.88], abs=0.3) and got[:, 0].std() == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("gyro_p", [0.0, 1.0])
def test_turn_from_the_pictures_reaches_the_filter_with_its_uncertainty(monkeypatch, gyro_p):
    """Without a gyro: the errors of the file add up and the filter hears how far to trust them; with one nothing of it is used."""
    from sim import rl_push_env_v2 as V
    env, heard, gyro = RLPushEnvV2(two_levels(turn=((2.0, 2.0), (0.5, 0.5))), gyro_p=gyro_p), [], V.GyroPose.gyro
    monkeypatch.setattr(V.GyroPose, "gyro", lambda self, a, sd=None: (heard.append((a, sd, env.pose[2])), gyro(self, a, sd))[1])
    env.reset(3)
    for _ in range(15):
        if not env.done:
            env.step(0)
    env.close()
    angle, sd, yaw = zip(*heard)
    if gyro_p:
        assert set(sd) == {None}
        return
    assert set(sd) == {1.5, 6.0} and len(sd) > 10
    error = angle[-1] - angle[0] - math.degrees(yaw[-1] - yaw[0]) - sum(0.5 if v == 1.5 else 2.0 for v in sd[1:])
    assert math.remainder(error, 360.0) == pytest.approx(0.0, abs=1e-6)


def test_a_can_out_of_view_is_mostly_reported_near_its_true_place():
    """Hidden behind another can, just beyond the edge, far away: each with its own share, and the true can or a place that is not there."""
    d, q = noise_file(), dict(reported_bearing_deg_q10_50_90=[-1, 0, 1], reported_range_m_q10_50_90=[0.29, 0.3, 0.31])
    c = lambda p, true, **kw: dict(p=p, p_after_seen=p, p_after_missed=p, near_true=true, **q,
                                   error=dict(toward_middle_deg=5.0, bearing_sd_deg=0.5, range_ratio=0.9, range_sd=0.01), **kw)
    away = c(0.05, 0.5)
    del away["error"]                                       # not measured: never the true can
    for w in d["cans"]["false"].values():
        w.update(hidden=c(0.6, 1.0), edge=c(0.2, 0.5, max_bearing_deg=45.0), away=away)
    rel = REL.copy()
    rel[1] = [0.8, 0.1]                                                                          # behind can 0
    rel[3] = 0.6 * math.cos(math.radians(-42)), 0.6 * math.sin(math.radians(-42))                # beyond the edge, right
    assert visible(rel, 0.0)[:4].tolist() == [True, False, False, False] and visible(rel, 0.0, cover=False)[1]
    e = episode(d)
    out = [e.sight(rel, NONE, NONE, 0.0) for _ in range(6000)]
    vis = np.array([o[1] for o in out])
    assert vis[:, :4].mean(0) == pytest.approx([1.0, 0.6, 0.05, 0.2], abs=0.03)
    at = lambda i: np.array([(o[2][i], math.hypot(*o[0][i])) for o in out if o[1][i]])
    assert at(1).mean(0) == pytest.approx([math.degrees(math.atan2(0.1, 0.8)) - 5.0, 0.9 * math.hypot(0.8, 0.1)], abs=0.1)
    edge, true = at(3), at(3)[:, 0] < -20.0
    assert true.mean() == pytest.approx(0.5, abs=0.06) and edge[true].mean(0) == pytest.approx([-37.0, 0.54], abs=0.2)
    assert edge[~true].mean(0) == pytest.approx([0.0, 0.3], abs=0.2) and at(2)[:, 1].mean() == pytest.approx(0.3, abs=0.02)


@pytest.mark.parametrize("held", [False, True])
def test_the_new_file_keeps_its_shares(held):
    """A goal that stays in one class for long: the shares of the levels are those the measured chain settles at."""
    if not (RESULTS / "obsv2_noise_v2.json").exists():
        pytest.skip("no NetResearch")
    m, inside = PerceptNoise(RESULTS / "obsv2_noise_v2.json"), np.arange(4) == (0 if held else 9)
    g = json.loads((RESULTS / "obsv2_noise_v2.json").read_text(encoding="utf-8"))["goals"]["with_can" if held else "no_can"]
    for bearing, want in ((0.0, g["60-100"]["levels"]), (42.0, g["false"]["edge"]["levels"]), (120.0, g["false"]["B"]["levels"])):
        rel = REL.copy()
        rel[5] = 0.8 * math.cos(math.radians(bearing)), 0.8 * math.sin(math.radians(bearing))
        v = []
        for s in range(40):
            e = m.episode(np.random.default_rng(s), capture_params(live_defaults("robot_v3")))
            v += [e.sight(rel, inside, NONE, 0.0)[1][5] for _ in range(250)]
        assert [np.mean(np.isclose(v, x)) for x in (0.0, 0.7, 0.95)] == pytest.approx(np.linalg.matrix_power(np.array(want["matrix"]), 99)[0], abs=0.03), bearing
    assert m.turn is not None and PerceptNoise(noise_file()).turn is None
