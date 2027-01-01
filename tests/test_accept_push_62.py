import json

import numpy as np

import bench.accept_push_62 as A
import bench.teacher_gentle as T
from robot.planner.rl_push import RL_ACT_DIM
from sim.percept_noise import PerceptNoise
from sim.rl_push_env_v2 import RLPushEnvV2
from tests.test_rl_push_env_v2 import noise_file


class Ahead:
    """A net that always walks ahead if it may."""
    obs_dim, act_dim, hidden = 46, RL_ACT_DIM, 0

    def act_greedy(self, obs, mask=None):
        return 1 if mask is None or mask[1] else int(np.flatnonzero(mask)[-1])


def test_same_scene_for_every_net_and_a_report(tmp_path, capsys):
    T._W.update(env=RLPushEnvV2, noise=[(PerceptNoise(noise_file()), 1.0)])
    A._N.update(v5=Ahead(), x=Ahead())
    rows = [A.run(("second", g, i, n)) for g in A.GAITS for i in (0, 1) for n in ("v5", "x")]
    for a, b in zip(rows[::2], rows[1::2]):
        assert {**a, "net": ""} == {**b, "net": ""}
    assert [r["gyro"] for r in rows[:4]] == [True, True, False, False] and all(isinstance(r["on_map"], bool) for r in rows)
    f = tmp_path / "x.jsonl"
    f.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    A.report(str(f))
    out = capsys.readouterr().out
    assert "never on the map" in out and out.count("against v5: +0 -0") == 2
