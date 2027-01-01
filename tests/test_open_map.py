"""Unknown things in the simulator, frame_objects_v1, the open map beside the map of the four cans (ProveNet wiki/20 14.2)."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from bench.sim_obstacle import make_scene, setup
from robot.map_view import MapSnapshot, render_map
from robot.planner.frame_objects import D, N, FrameObjects, seen_from
from robot.planner.open_map import LOST_MISSES, OpenMap
from sim.frame_oracle import OracleError, SimOracle, look_vector
from sim.hexapush_sim import CAN_H, CAN_R, CAN_RGB, TABLE_X, TABLE_Y, HexaPushSim, Randomization, SimConfig
from sim.rl_push_env_v2 import RLPushEnvV2
from tests.test_rl_push_env_v2 import noise_file


def sim_with(foreign, seed=5, **rand):
    return HexaPushSim(SimConfig(max_steps=10 ** 6, spec="sim_s1_v7", render=False, rand=Randomization(foreign=foreign, **rand)), seed=seed)


# -- simulator ---------------------------------------------------------------------------------------------------------
def test_unknown_things_do_not_change_the_scene_around_them():
    for seed in range(4):
        a, b = sim_with((0, 0), seed), sim_with((3, 3), seed)
        a.reset(1), b.reset(1)
        assert a.foreign_things() == [] and not [n for n in range(a.model.nbody) if a.model.body(n).name.startswith("foreign")]
        assert np.allclose(a.cans_xyz(), b.cans_xyz(), atol=1e-4) and np.allclose(a.robot_pose(), b.robot_pose(), atol=1e-4)
        assert a.rng.random() == b.rng.random() and a.v7_rng.random() == b.v7_rng.random() and a.lie_rng.random() == b.lie_rng.random()


def test_they_stand_free_on_the_table_in_the_scenes_of_the_bench():
    kinds = set()
    for e in range(12):
        sim = sim_with((3, 3), e)
        setup(sim, make_scene("push_cross", 7, e))
        things, robot = sim.foreign_things(), sim.robot_pose()[:2]
        assert len(things) == 3
        solid = [(c[:2], CAN_R) for c in sim.cans_xyz()] + [(t["xy"], t["radius"]) for t in things]
        for i, t in enumerate(things):
            kinds.add(t["kind"])
            assert abs(t["xy"][0]) < TABLE_X and abs(t["xy"][1]) < TABLE_Y and math.dist(t["xy"], robot) > 0.2
            assert all(math.dist(t["xy"], p) > t["radius"] + r for p, r in solid[:4 + i])
    assert kinds == {"can", "block", "cup"}


def test_the_robot_can_push_one():
    sim = sim_with((1, 1))
    setup(sim, make_scene("push_cross", 7, 0))
    sim.set_robot_pose(-0.3, 0.0, 0.0)
    for a in sim.can_adr:
        sim.data.qpos[a + 1] = 0.3
    a = sim._foreign_adr(0)
    sim.data.qpos[a:a + 2] = -0.1, 0.0
    for _ in range(4):
        sim.step(1)
    assert sim.foreign_things()[0]["xy"][0] > -0.05


# -- contract ----------------------------------------------------------------------------------------------------------
def one_thing(dx=0.4, dy=0.0, rgb=CAN_RGB[0], slot=0) -> FrameObjects:
    f, source = FrameObjects(), ["none"] * N
    f.obj[slot], f.dx[slot], f.dy[slot], f.radius[slot], f.valid[slot], source[slot] = 1.0, dx, dy, CAN_R, True, "sim_oracle"
    f.z[slot], f.source = look_vector("can", rgb, CAN_R, CAN_H), tuple(source)
    return f


def test_contract_through_json_and_back():
    f = one_thing(slot=7)
    g = FrameObjects.from_dict(json.loads(json.dumps(f.to_dict())))
    assert all(np.array_equal(getattr(f, k), getattr(g, k)) for k in ("obj", "dx", "dy", "radius", "z", "valid")) and f.source == g.source
    assert FrameObjects().check().to_dict()["slots"] == []


@pytest.mark.parametrize("wrong", [dict(version="frame_objects_v2"), dict(obj=np.ones(N, np.float32)), dict(z=np.ones((N, D), np.float32)),
                                   dict(source=("none",) * N), dict(source=("camera",) + ("none",) * (N - 1)), dict(dx=np.full(N, np.nan)),
                                   dict(radius=np.zeros(N, np.float32)), dict(valid=np.zeros(N + 1, bool))])
def test_what_breaks_the_contract_is_refused(wrong):
    with pytest.raises(ValueError):
        replace(one_thing(), **wrong).check()


# -- source: truth of the simulator ------------------------------------------------------------------------------------
def test_oracle_reports_what_is_in_the_picture_and_nothing_else():
    seen = 0
    for e in range(8):
        sim = sim_with((3, 3), e)
        setup(sim, make_scene("push_cross", 7, e))
        o = SimOracle(sim, e)
        f, xy = o.look(), np.vstack([sim.cans_xyz()[:, :2]] + [t["xy"] for t in sim.foreign_things()])
        r = np.array([CAN_R] * 4 + [t["radius"] for t in sim.foreign_things()])
        want = sim.to_robot(xy)[seen_from(sim.to_robot(xy), r, *o.head())]
        got = np.stack([f.dx, f.dy], -1)[f.valid]
        assert sorted(map(tuple, got.round(4))) == sorted(map(tuple, want.astype(np.float32).round(4)))
        seen += len(got)
    assert seen > 10


def test_what_stands_behind_something_is_not_seen():
    assert seen_from([[0.3, 0.0], [0.6, 0.0], [0.6, 0.2], [-0.3, 0.0]], [0.04] * 4, 0.0, 0.0).tolist() == [True, False, True, False]


def test_the_four_cans_look_different():
    z = np.array([look_vector("can", c, CAN_R, CAN_H) for c in CAN_RGB])
    assert (z @ z.T - np.eye(4)).max() < 0.7


# -- open map ----------------------------------------------------------------------------------------------------------
POSE = (0.1, -0.1, math.radians(90))


def test_a_thing_gets_its_place_on_the_table_and_keeps_its_number():
    m = OpenMap()
    m.update(one_thing(), POSE, 0.0, 0.0)
    assert m.things() == []                                       # seen once: not yet
    m.update(one_thing(slot=5), POSE, 0.0, 0.0)
    (t,) = m.things()
    assert t.id == 0 and t.xy == pytest.approx((0.1, 0.3)) and m.circles()[0] == pytest.approx((0.1, 0.3, CAN_R))


def test_same_place_other_look_is_another_thing():
    m = OpenMap()
    for _ in range(2):
        m.update(one_thing(), POSE, 0.0, 0.0)
    for _ in range(2):
        m.update(one_thing(rgb=CAN_RGB[2], slot=3), POSE, 0.0, 0.0)
    assert len(m.things()) == 2


def test_far_away_the_distance_jumps_and_it_stays_one_thing():
    for far, apart, n in ((0.70, 0.13, 1), (0.20, 0.13, 0)):
        m = OpenMap()
        m.update(one_thing(far), POSE, 0.0, 0.0)
        m.update(one_thing(far + apart), POSE, 0.0, 0.0)
        assert len(m.things()) == n


def test_gone_only_when_it_should_be_in_the_picture():
    m = OpenMap()
    for _ in range(2):
        m.update(one_thing(), POSE, 0.0, 0.0)
    for _ in range(20):                                           # looks away
        m.update(FrameObjects(), (*POSE[:2], math.radians(-90)), 0.0, 0.0)
    assert len(m.things()) == 1 and m.things()[0].age == 20
    m.update(FrameObjects(), None, 0.0, 0.0)                      # does not know where it is
    for _ in range(LOST_MISSES):
        assert len(m.things()) == 1
        m.update(FrameObjects(), POSE, 0.0, 0.0)
    assert m.things() == []


def test_whole_table_with_errors():
    """Robot turns once on the spot: what it saw is on the map near where it stands, and little else."""
    missing = far = extra = total = 0
    for e in range(6):
        sim = sim_with((3, 3), e)
        setup(sim, make_scene("push_cross", 7, e))
        m, o, seen = OpenMap(), SimOracle(sim, e, OracleError.some()), np.zeros(7, int)
        for _ in range(30):
            xy = np.vstack([sim.cans_xyz()[:, :2]] + [t["xy"] for t in sim.foreign_things()])
            r = [CAN_R] * 4 + [t["radius"] for t in sim.foreign_things()]
            seen += seen_from(sim.to_robot(xy), r, *o.head())
            m.update(o.look(), sim.robot_pose(), *o.head())
            sim.step(3)
        there = np.array([t.xy for t in m.things()])
        near = np.array([np.hypot(*(there - p).T).min() for p in xy[seen >= 4]])
        total, missing, far = total + len(near), missing + int((near > 0.15).sum()), far + int((near > 0.08).sum())
        extra += max(0, len(there) - int((seen >= 1).sum()))
    assert total > 25 and missing <= 1 and far <= total // 5 and extra <= 3


# -- beside the map of the four cans, never in its way -----------------------------------------------------------------
class _Both(RLPushEnvV2):
    """Runs the open map beside everything else, as the display would."""
    def _frame(self):
        a = super()._frame()
        if self.t == 0:
            self.oracle, self.open_map = SimOracle(self.sim, 1, OracleError.some()), OpenMap()
        self.open_map.update(self.oracle.look(), self.stack.pf.pose, *self.oracle.head())
        return a


@pytest.mark.parametrize("foreign", [(0, 0), (3, 3)])
def test_the_robot_does_the_same_with_and_without_the_open_map(foreign):
    from robot.planner.rl_push import load_rl_checkpoint
    from robot.profile import live_defaults
    try:
        net, _ = load_rl_checkpoint(live_defaults("robot_v5")["rl_weights"])
    except OSError:
        pytest.skip("RL weights not here")
    runs = []
    for cls in (RLPushEnvV2, _Both):
        env, did = cls(noise_file(p=0.8), net=net, profile="robot_v5", carrying_scale=None, foreign=foreign), []
        move = env._move
        env._move = lambda a: (did.append((a, *env.pose, *env.stack.pf.pose, *env.cans.ravel())), move(a))[1]
        for seed in range(2):
            env.rollout(seed)
            did.append((env.reason, env.rng.random()))
        runs.append(did)
        if cls is _Both:
            assert env.open_map.things()
        env.close()
    assert len(runs[0]) > 100 and runs[0] == runs[1]


def test_drawn_faintly_and_only_when_there():
    snap = MapSnapshot(pose=(-0.3, 0.0, 0.0), pose_valid=True, cans_xy=np.array([[0.2, 0.1]] + [[np.nan] * 2] * 3), can_known=np.array([True] + [False] * 3),
                       can_age=np.zeros(4, int))
    plain = render_map(snap).astype(int)
    assert np.array_equal(plain, render_map(replace(snap, extra_objects=())))
    drawn = render_map(replace(snap, extra_objects=((0.2, 0.1, 0.03), (0.4, -0.2, 0.05), (math.nan, 0.0, 0.05)))).astype(int)
    diff = np.abs(drawn - plain).max(-1)
    assert 0 < (diff > 0).sum() < 2500 and diff.max() < 130
    red = np.all(plain == (225, 58, 52), -1)                       # the can of the robot's own map stays as it is
    assert red.sum() > 50 and not diff[red].any()
