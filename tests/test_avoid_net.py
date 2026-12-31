"""Two push nets and the rule that chooses: without a marked can close by the first one drives exactly as alone."""

from types import SimpleNamespace

import numpy as np
import pytest

from robot.planner import avoid_net as A
from robot.planner.command_stack import CommandStack, goal_commands
from robot.planner.gyro_pose import GyroPose
from robot.planner.rl_push import OBS_V1_DIM, OBS_V2_DIM, RL_ACT_DIM, NumpyRLPushNet, load_rl_checkpoint
from sim.percept_noise import PerceptNoise
from sim.rl_push_env_v2 import RLPushEnvV2
from tests.test_rl_push_env_v2 import noise_file


def weights(seed, dim=OBS_V2_DIM):
    r = np.random.default_rng(seed)
    shapes = {"body.0.weight": (128, dim), "body.0.bias": (128,), "body.2.weight": (128, 128), "body.2.bias": (128,),
              "policy.weight": (RL_ACT_DIM, 128), "policy.bias": (RL_ACT_DIM,)}
    return {k: r.normal(0, 0.3, s).astype(np.float32) for k, s in shapes.items()}


def save(path, seed, version="obs_v2", dim=OBS_V2_DIM):
    np.savez(str(path), obs_version=version, obs_dim=dim, act_dim=RL_ACT_DIM, hidden=128, **{f"sd__{k}": v for k, v in weights(seed, dim).items()})
    return path


class Ahead:
    """To the target can or turn towards it. Notes every question."""
    obs_dim, act_dim, hidden = OBS_V2_DIM, RL_ACT_DIM, 128

    def __init__(self, other=False):
        self.other, self.seen = other, []

    def act_greedy(self, obs, mask=None):
        self.seen.append(obs.copy())
        a = 1 if obs[5] and abs(obs[3]) < 0.25 else 3 if (obs[3] >= 0) != self.other else 4
        return a if mask is None or mask[a] else 0


def drive(net, task, seed, steps=120):
    env = RLPushEnvV2(PerceptNoise(noise_file()), net=net, tasks={task: 1.0}, max_steps=steps)
    try:
        return repr(env.rollout(seed=seed)), env.cans.copy(), env.stack
    finally:
        env.close()


def test_one_file_with_two_nets_answers_like_each_of_them(tmp_path):
    f = A.join_nets(save(tmp_path / "a.npz", 1, "obs_v1", OBS_V1_DIM), save(tmp_path / "b.npz", 2), tmp_path / "ab.npz")
    net, meta = load_rl_checkpoint(f)
    assert isinstance(net, A.TwoNets) and meta["nets"] == 2 and meta["obs_version"] == "obs_v1" and net.obs_dim == OBS_V1_DIM
    for part, seed, dim in ((net.base, 1, OBS_V1_DIM), (net.avoid, 2, OBS_V2_DIM)):
        x = np.random.default_rng(0).normal(size=(50, dim)).astype(np.float32)
        assert part.obs_dim == dim and (part.logits(x) == NumpyRLPushNet(weights(seed, dim), obs_dim=dim).logits(x)).all()
    one, meta = load_rl_checkpoint(tmp_path / "a.npz")
    assert isinstance(one, NumpyRLPushNet) and meta["nets"] == 1


def test_only_an_obs_v2_net_can_drive_around(tmp_path):
    with pytest.raises(ValueError):
        A.join_nets(save(tmp_path / "a.npz", 1), save(tmp_path / "b.npz", 2, "obs_v1", OBS_V1_DIM), tmp_path / "ab.npz")
    old = Ahead()
    old.obs_dim = OBS_V1_DIM
    with pytest.raises(ValueError):
        A.TwoNets(Ahead(), old)


def test_every_stack_gets_its_own_and_without_one_there_is_no_answer():
    net = A.TwoNets(Ahead(), Ahead())
    a, b = (CommandStack(net, goal_commands(0), GyroPose(), origin="planner") for _ in range(2))
    assert a.rl.net is not b.rl.net and a.rl.net.stack is a and b.rl.net.stack is b and net.stack is None
    with pytest.raises(RuntimeError):
        net.act_greedy(np.zeros(OBS_V2_DIM, np.float32))


@pytest.mark.parametrize("seed", (3, 4))
def test_without_a_mark_it_drives_as_the_first_net_alone(seed, monkeypatch):
    monkeypatch.setattr("sim.rl_push_env_v2.AVOID_P", 0.0)
    second = Ahead(other=True)
    two, alone = drive(A.TwoNets(Ahead(), second), "point", seed), drive(Ahead(), "point", seed)
    assert two[2].rl.net.steps > 0 and two[2].rl.net.avoid_steps == 0 and not second.seen
    assert two[0] == alone[0] and (two[1] == alone[1]).all()


def test_with_a_marked_can_close_by_the_second_net_answers():
    first, second = Ahead(), Ahead()
    net = drive(A.TwoNets(first, second), "avoid", 3)[2].rl.net
    assert net.avoid_steps == len(second.seen) > 0 and net.steps == len(first.seen) + len(second.seen)
    marked = lambda seen: [o[39:42].any() for o in seen]
    assert all(marked(second.seen))


def test_the_second_net_that_answers_the_same_changes_nothing():
    a, b = drive(A.TwoNets(Ahead(), Ahead()), "avoid", 5), drive(Ahead(), "avoid", 5)
    assert a[0] == b[0] and (a[1] == b[1]).all()


def test_the_first_net_is_asked_with_its_own_values_and_the_second_with_obs_v2():
    first, second = Ahead(), Ahead()
    first.obs_dim = OBS_V1_DIM
    drive(A.TwoNets(first, second), "avoid", 3)
    assert {len(o) for o in first.seen} == {OBS_V1_DIM} and {len(o) for o in second.seen} == {OBS_V2_DIM}


def asked(monkeypatch, steps, again_m=0.0):
    """steps: (command, marked can close, no_progress_steps[, its distance]) -> which net answered each of them"""
    now = {}
    monkeypatch.setattr(A, "marked_close", lambda s: now["close"])
    monkeypatch.setattr(A, "marked_distance", lambda s: now["far"])
    stack = SimpleNamespace(order=None, no_progress_steps=0, rl=SimpleNamespace(obs_v2=np.zeros(OBS_V2_DIM)))
    a, b = (SimpleNamespace(obs_dim=OBS_V2_DIM, act_dim=RL_ACT_DIM, hidden=128, act_greedy=lambda o, m, k=k: k) for k in (0, 1))
    net, out = A.TwoNets(a, b, again_m=again_m).bind(stack), ""
    for stack.order, now["close"], stack.no_progress_steps, now["far"] in ((*x, 0.7)[:4] for x in steps):
        out += "ab"[net.act_greedy(np.zeros(OBS_V2_DIM))]
    return out, net


def test_without_progress_the_first_net_finishes_the_command(monkeypatch):
    grab, carry = object(), object()
    out, net = asked(monkeypatch, [(grab, True, 9), (grab, False, 30), (grab, True, 9), (grab, True, 10), (grab, True, 0), (carry, True, 0)])
    assert out == "babaab" and net.handed_over == 1          # not close by: nothing to give back; the next command starts afresh


def test_after_enough_steps_the_first_net_finishes_the_command(monkeypatch):
    grab, carry = object(), object()
    out, net = asked(monkeypatch, [(grab, True, 0)] * 20 + [(grab, False, 0)] * 5 + [(grab, True, 0)] * 25 + [(carry, True, 0)])
    assert out == "b" * 20 + "a" * 5 + "b" * 20 + "a" * 5 + "b" and net.avoid_steps == 41


def test_given_back_far_away_it_is_asked_once_more_close_by(monkeypatch):
    carry, grab = object(), object()
    far, near = [(carry, True, 9, 0.7), (carry, True, 10, 0.7), (carry, True, 2, 0.5)], [(carry, True, 3, 0.35), (carry, True, 12, 0.3), (carry, True, 13, 0.3)]
    assert asked(monkeypatch, far + near)[0] == "baaaaa"                                    # a file without again_m: as before
    out, net = asked(monkeypatch, far + near, 0.35)
    assert out == "baabba" and net.again == 1 and net.handed_over == 2                      # ten new steps, counted from there
    out, net = asked(monkeypatch, far + near + [(carry, True, 0, 0.6), (carry, True, 0, 0.3), (grab, True, 0, 0.3)], 0.35)
    assert out == "baabba" + "aab" and net.again == 1                                       # only once in a command


def test_given_back_close_by_it_stays_given_back(monkeypatch):
    carry = object()
    out, net = asked(monkeypatch, [(carry, True, 9, 0.3), (carry, True, 10, 0.3), (carry, True, 0, 0.6), (carry, True, 0, 0.2)], 0.35)
    assert out == "baaa" and net.again == 0


def test_new_progress_does_not_shorten_the_second_time(monkeypatch):
    carry = object()
    steps = [(carry, True, 10, 0.7), (carry, True, 9, 0.3), (carry, True, 0, 0.3), (carry, True, 9, 0.3), (carry, True, 10, 0.3)]
    assert asked(monkeypatch, steps, 0.35)[0] == "abbba"


def test_the_distance_is_part_of_the_file(tmp_path):
    a, b = save(tmp_path / "a.npz", 1, "obs_v1", OBS_V1_DIM), save(tmp_path / "b.npz", 2)
    assert load_rl_checkpoint(A.join_nets(a, b, tmp_path / "ab.npz"))[0].again_m == 0.0
    net = load_rl_checkpoint(A.join_nets(a, b, tmp_path / "c.npz", 0.35))[0]
    stack = CommandStack(net, goal_commands(0), GyroPose(), origin="planner")
    assert net.again_m == 0.35 == stack.rl.net.again_m


def test_the_distance_to_the_marked_can():
    st = SimpleNamespace(cans_world_xy=np.array([[0.3, 0.4], [0.1, 0.0], [np.nan, np.nan], [0.0, 0.0]]), can_known=[True, True, False, True], pose_xy_yaw=(0.0, 0.0, 1.0))
    stack = SimpleNamespace(_now=(st, None), order=SimpleNamespace(avoid=(0, 2)))
    assert A.marked_distance(stack) == pytest.approx(0.5)
    stack.order.avoid = (2,)
    assert A.marked_distance(stack) == float("inf")
