"""The rule and the scenes of bench/accept_encoder.py, without pictures and nets."""
import json

import pytest

from bench import accept_encoder as E
from bench import accept_obs_v2 as A


def test_scenes_are_new_and_go_to_a_goal():
    a = [E.task(i) for i in range(0, E.TASKS, 10)]
    assert E.TASKS == 200 and len({json.dumps(t["scene"], sort_keys=True) for t in a}) == len(a)
    assert all("<goal _ " in t["commands"][1] and t["marked"] is None for t in a) and {t["slip"] for t in a} == {True, False}
    assert not set(E.SEEDS) & {*A.GOAL_SEEDS, A.RAIL_SEED}


def write(path, net, good, pose, n=200, code="a"):
    d = lambda ok: dict(step=40, there=ok, at_14=ok, short_cm=0.0, target_cm=3.0, pose_cm=4.0, yaw_deg=1.0)
    row = lambda ok: dict(solved=ok, foreign_cm=0.0, wrong_capture=False, down=d(ok), help=False, wrong_set_down=not ok, steps=50, reason="DONE", grip=[5, 5, 0])
    path.write_text("".join(json.dumps(dict(net=net, pose=pose, profile=E.PROFILE, code=code, set="goal", i=i, **row(i < good))) + "\n" for i in range(n)), encoding="utf-8")
    return path


@pytest.mark.parametrize("gyro, vo, accepted", [(150, 150, True), (149, 160, False), (160, 149, False)])
def test_five_points_in_each_mode(tmp_path, gyro, vo, accepted):
    new = [write(tmp_path / "ng", "new", gyro, "gyro"), write(tmp_path / "nv", "new", vo, "vo")]
    old = [write(tmp_path / "og", "old", 160, "gyro"), write(tmp_path / "ov", "old", 160, "vo")]
    assert E.report(new, old) == accepted


def test_half_a_run_or_another_state_is_not_judged(tmp_path, capsys):
    f = write(tmp_path / "x", "n", 150, "gyro")
    assert not E.report([f], [f]) and "vo: NOT COMPLETE" in capsys.readouterr().out
    with pytest.raises(ValueError):
        E.report([f], [write(tmp_path / "y", "o", 150, "gyro", code="b")])
