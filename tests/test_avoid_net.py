"""Two push nets and the rule that chooses: without a marked can close by the first one drives exactly as alone."""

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
    f = A.join_nets(save(tmp_path / "a.npz", 1), save(tmp_path / "b.npz", 2), tmp_path / "ab.npz")
    net, meta = load_rl_checkpoint(f)
    assert isinstance(net, A.TwoNets) and meta["nets"] == 2 and net.obs_dim == OBS_V2_DIM
    x = np.random.default_rng(0).normal(size=(50, OBS_V2_DIM)).astype(np.float32)
    for part, seed in ((net.base, 1), (net.avoid, 2)):
        assert (part.logits(x) == NumpyRLPushNet(weights(seed), obs_dim=OBS_V2_DIM).logits(x)).all()
    one, meta = load_rl_checkpoint(tmp_path / "a.npz")
    assert isinstance(one, NumpyRLPushNet) and meta["nets"] == 1


def test_two_nets_that_do_not_fit_are_refused(tmp_path):
    with pytest.raises(ValueError):
        A.join_nets(save(tmp_path / "a.npz", 1), save(tmp_path / "b.npz", 2, "obs_v1", OBS_V1_DIM), tmp_path / "ab.npz")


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
