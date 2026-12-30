"""The teacher for driving around a marked can (training only): what it may see, what it answers, and that it disturbs nothing."""

import numpy as np
import pytest

pytest.importorskip("torch")
from robot.planner.contracts import FORWARD, STOP
from robot.planner.rl_push import OBS_V2_DIM
from sim import avoid_teacher as T
from sim.percept_noise import PerceptNoise
from sim.rl_push_env_v2 import RLPushEnvV2
from tests.test_rl_push_env_v2 import noise_file

SEEDS = (3, 4, 5)


class Driver:
    """Stands where the push net stands. by: "teacher" drives, "net" = a fixed rule drives and the teacher looks on, "alone" = without it."""
    obs_dim = OBS_V2_DIM

    def __init__(self, by, each=None):
        self.by, self.each, self.teacher, self.acts, self.asked = by, each, T.AvoidTeacher(), [], 0

    def act_greedy(self, obs, mask=None):
        a = FORWARD if obs[5] and abs(obs[3]) < 0.25 else 3 if obs[3] >= 0 else 4      # to the target can or turn towards it
        a = a if mask is None or mask[a] else STOP
        if self.by != "alone":
            stack = self.env.stack
            c, self.asked = self.teacher.costs(stack, mask), self.asked + self.teacher.asked(stack)
            if self.each:
                self.each(self, stack, mask, c)
            if self.by == "teacher" and np.isfinite(c).any():
                a = int(np.argmin(c))
        self.acts.append(a)
        return a


def drive(by, seed, each=None, steps=90):
    d = Driver(by, each)
    env = RLPushEnvV2(PerceptNoise(noise_file()), net=d, tasks={"avoid": 1.0}, max_steps=steps)
    d.env = env
    try:
        info = env.rollout(seed=seed)
        return d, info, env.cans.copy(), env.rng.random()
    finally:
        env.close()


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_looking_on_changes_nothing(seed):
    a, b = drive("alone", seed), drive("net", seed)
    assert a[0].acts == b[0].acts and repr(a[1]) == repr(b[1]) and (a[2] == b[2]).all() and a[3] == b[3] and b[0].teacher.plans > 0


def test_only_the_map_of_the_robot_counts_and_the_kept_plan_is_the_same_plan():
    same, seen = [], []

    def each(d, stack, mask, c):
        if len(d.acts) % 6 or not np.isfinite(c).any():
            return
        env, cans, pose = d.env, d.env.cans, d.env.pose
        env.cans, env.pose = cans + 0.2, pose + 0.3                 # the truth is somewhere else, the map is not
        other = d.teacher.costs(stack, mask)
        env.cans, env.pose = cans, pose
        assert (other == c).all()
        fresh = T.AvoidTeacher().costs(stack, mask)
        assert (np.isfinite(fresh) == np.isfinite(c)).all()
        ok = np.isfinite(c)
        same.append(fresh[np.argmin(c)] <= fresh[ok].min() + 1.0)
        seen.append(d.teacher.asked(stack))
    for seed in SEEDS:
        drive("net", seed, each)
    assert len(same) > 15 and np.mean(same) >= 0.95 and any(seen)


def test_costs_cover_the_allowed_actions_only():
    n = []

    def each(d, stack, mask, c):
        assert c.shape == (7,) and c.dtype == np.float32 and np.isinf(c[STOP])
        if not np.isfinite(c).any():
            assert not d.teacher.asked(stack)
            return
        only = np.zeros(7, bool)
        only[[STOP, 5]] = True
        assert np.isfinite(d.teacher.costs(stack, only)).tolist() == [i == 5 for i in range(7)]
        assert np.isinf(d.teacher.costs(stack, np.zeros(7, bool))).all()
        n.append(stack.order.action)
    drive("teacher", SEEDS[0], each)
    assert "GRAB" in n


def look(marked, target=(0.45, 0.0), action="GRAB"):
    """Robot in the middle, looking along +x."""
    from types import SimpleNamespace as N
    cans = np.array([target, marked, (-0.6, 0.3), (np.nan, np.nan)])
    st = N(pose_xy_yaw=np.zeros(3), pose_valid=True, cans_world_xy=cans, can_known=np.isfinite(cans[:, 0]))
    return N(order=N(action=action, avoid=(1,), goal=None, tol_m=0.05), _now=(st, N(pixel_target_in_pusher=False)), rl=N(tc=0),
             _target_now=lambda st: (0.6, 0.0))


def test_when_it_is_asked():
    t = T.AvoidTeacher()
    for marked, asked in (((0.25, 0.15), True), ((0.25, 0.23), False), ((-0.15, 0.10), True), ((-0.3, 0.0), False), ((np.nan, np.nan), False)):
        assert t.asked(look(marked)) == asked, marked
    s = look((0.25, 0.15))
    s._now[0].can_known[0] = False                                  # where is the target can?
    assert not t.asked(s) and np.isinf(t.costs(s)).all()
    s = look((0.25, 0.15))
    s.order.avoid = ()
    assert not t.asked(s)


def test_it_goes_round_a_can_in_the_way():
    t = T.AvoidTeacher()
    free = t.costs(look((0.25, 0.30)))
    t.reset()
    blocked = t.costs(look((0.24, 0.0)))
    assert np.argmin(free) == FORWARD and np.argmin(blocked) != FORWARD
    assert free.min() + 8 < blocked.min() < T.HIT                   # the way round is longer, but cheaper than going through
