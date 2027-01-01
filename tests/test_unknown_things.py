"""The bridge from the open map to the second push net (bench/unknown_things.py), without pictures and nets."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from bench import unknown_things as U
from robot.planner.avoid_net import TwoNets
from robot.planner.contracts import CaptureState, E3aState
from robot.planner.open_map import OpenMap, Thing
from sim.frame_oracle import look_vector


class Net:
    def __init__(self, dim, a):
        self.obs_dim, self.act_dim, self.hidden, self.a, self.got = dim, 7, 8, a, None

    def act_greedy(self, obs, mask=None):
        self.got = np.array(obs)
        return self.a


def bridge(things=(), avoid=(), cans=((0.6, 0.0), (-0.5, 0.3), (0.2, 0.35), (0.3, -0.35))):
    st = E3aState(pose_xy_yaw=np.zeros(3), pose_valid=True, cov_pose=np.eye(3) * 1e-4, cans_world_xy=np.array(cans, float), can_known=np.ones(4, bool),
                  can_age_steps=np.zeros(4), head_pan_deg=0.0, goal_bearing_deg=(math.nan, math.nan), steps_since_goal_fix=0)
    order = SimpleNamespace(action="GRAB", avoid=tuple(avoid))
    s = SimpleNamespace(order=order, _now=(st, CaptureState(pixel_target_in_pusher=False, pixel_any_in_pusher=False)), held=None, no_progress_steps=0,
                        rl=SimpleNamespace(tc=0, obs_v2=np.zeros(46, np.float32)), _target_now=lambda _: (0.63, 0.0))
    m = OpenMap()
    m.all = [Thing(n, np.array(xy, float), 0.04, z, hits=3) for n, (xy, z) in enumerate(things)]
    return U.OpenNets(TwoNets(Net(36, 1), Net(46, 5), None, 0.35), s, m, U.can_looks()), s


WOOD = look_vector("block", (0.7, 0.5, 0.3), 0.04, 0.07)


def test_a_thing_in_the_way_is_shown_as_a_marked_can():
    net, s = bridge([((0.3, 0.05), WOOD)])
    assert net.act_greedy(np.zeros(36)) == 5 and net.ids == {0}
    o = net.avoid.got
    assert o[12:16] == pytest.approx((0.3, 0.05, 1, 0)) and o[39:42].tolist() == [1, 0, 0]
    assert o[16:18] == pytest.approx((0.2, 0.35)) and o[20:22] == pytest.approx((0.3, -0.35))       # the two nearest cans keep their places
    assert not s.rl.obs_v2.any() and s.order.avoid == ()                                          # the robot's own values stay


def test_cans_and_things_far_from_the_way_change_nothing():
    can = U.can_looks()[1]
    for things in ([], [((0.3, 0.3), WOOD)], [((0.3, 0.05), can)], [((0.57, 0.02), WOOD)]):         # the last one is the target can itself
        net, _ = bridge(things)
        assert net.act_greedy(np.zeros(36)) == 1 and net.avoid.got is None and net.avoid_steps == 0


def test_it_gives_up_as_with_a_marked_can():
    net, s = bridge([((0.3, 0.05), WOOD)])
    s.no_progress_steps = 9
    assert net.act_greedy(np.zeros(36)) == 5
    s.no_progress_steps = 10
    assert net.act_greedy(np.zeros(36)) == 1 and net.handed_over == 1
    s.no_progress_steps = 0
    assert net.act_greedy(np.zeros(36)) == 1                                                       # until the command ends
    s.order = SimpleNamespace(action="GRAB", avoid=())
    assert net.act_greedy(np.zeros(36)) == 5


def test_the_thing_stands_beside_the_way():
    from sim.hexapush_sim import CAN_R, HexaPushSim, Randomization, SimConfig
    for i in (0, 1, 2, 3):
        sc = U.task(i, U.PILOT)["scene"]
        sim = HexaPushSim(SimConfig(max_steps=10 ** 6, spec="sim_s1_v7", render=False, rand=Randomization(foreign=(1, 1))), seed=i)
        U.B.setup(sim, sc)
        info, t = U.place_beside(sim, sc, np.random.default_rng(i)), sim.foreign_things()[0]
        assert 0 <= info["beside_cm"] <= 10 and info["leg"] in ("before", "after")
        assert all(math.dist(t["xy"], c) > CAN_R + t["radius"] for c in sim.cans_xyz()[:, :2])
        sim.close()
