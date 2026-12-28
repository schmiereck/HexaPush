"""The rules of the acceptance (ProveNet wiki/20 sections 12.4, 12.7) and its scenes, without pictures and nets."""
import json

import pytest

from bench import accept_obs_v2 as A
from robot.language.world import CAN_COLORS


@pytest.fixture(scope="module")
def tasks():
    return {n: [A.task(n, i) for i in range(16)] for n in ("goal", "rail", "free", "avoid", "plain")}


def test_the_same_scenes_every_time_and_none_twice(tasks):
    assert tasks["free"][3] == A.task("free", 3) and tasks["goal"][5] == A.task("goal", 5)
    assert len({json.dumps(t["scene"], sort_keys=True) for n in tasks if n != "plain" for t in tasks[n]}) == 64


def test_with_and_without_the_mark_only_the_mark_differs(tasks):
    for a, p in zip(tasks["avoid"], tasks["plain"]):
        mark = f"<can {CAN_COLORS[a['marked']]} _ _ _>"
        assert a["scene"] == p["scene"] and a["slip"] == p["slip"] and a["marked"] == p["marked"] != a["scene"]["task"] // 2
        assert all(c.endswith(f"{mark}>") for c in a["commands"][:2]) and [c.replace(mark, "_") for c in a["commands"]] == p["commands"]


def test_rail_free_and_slip(tasks):
    assert all(0.29 <= abs(t["scene"]["cans"][t["scene"]["task"] // 2][1]) <= 0.36 for t in tasks["rail"])
    assert not any("<goal _ A _ _ _>" in t["commands"][1] or "<goal _ B _ _ _>" in t["commands"][1] for t in tasks["free"])
    assert {(t["slip"], t["scene"]["task"] % 2) for t in tasks["goal"]} == {(s, g) for s in (False, True) for g in (0, 1)}


def test_training_scenes_are_put_back():
    from sim import rl_push_env_v2 as V
    before = V.TRAIN_SCENES, V.AVOID_P
    A.task("free", 1)
    assert (V.TRAIN_SCENES, V.AVOID_P) == before and max(*A.GOAL_SEEDS, A.RAIL_SEED, A.BASE_SCENES[1] - 1) < before[0][0]


def test_the_exact_pose_is_for_free_targets_only():
    assert A.names("true", list(A.SETS)) == [("free", i) for i in range(60)]
    assert len(A.names("gyro", list(A.SETS))) == 240 + 48 + 60 + 2 * 120


def test_players_with_and_without_gyro():
    assert "_gyro" in A.player("robot_v4", "gyro") and "_canb" in A.player("robot_v4", "gyro")
    h1 = A.player("robot_v4", "h1")
    assert "_h1" in h1 and not any(x in h1 for x in ("_gyro", "_canb", "_wmap", "_railp"))


def row(solved=True, marked=None, held=False, foreign=0.0, wrong=False):
    return dict(solved=solved, marked_cm=marked, marked_held=held, foreign_cm=foreign, wrong_capture=wrong)


def results(goal=200, rail=30, free=15, avoid=60, plain=60, foreign=50):
    """So many are solved, so many marked cans touched, in so many goal scenes another can was pushed."""
    return {"goal": {i: row(i < goal, foreign=9.0 if i < foreign else 0.0) for i in range(240)}, "rail": {i: row(i < rail) for i in range(48)},
            "free": {i: row(i < free) for i in range(60)}, "avoid": {i: row(marked=9.0 if i < avoid else 0.0) for i in range(120)},
            "plain": {i: row(marked=9.0 if i < plain else 0.0) for i in range(120)}}


def verdict(new, old):
    return {k.split()[0]: ok for k, (ok, _) in A.judge(new, old).items()}


def test_a_better_net_passes_and_each_rule_can_fail_alone():
    old, good = results(), dict(goal=188, rail=40, free=30, avoid=40, foreign=40)
    assert set(verdict(results(**good), old).values()) == {True}
    for key, value, rule in (("goal", 187, "1a"), ("rail", 35, "1b"), ("free", 20, "3"), ("avoid", 55, "2b"), ("foreign", 50, "2a")):
        v = verdict(results(**{**good, key: value}), old)
        assert [k for k, ok in v.items() if not ok] == [rule], (key, v)


def test_only_the_same_scenes_can_be_compared():
    new = results()
    del new["rail"][7]
    with pytest.raises(ValueError):
        A.judge(new, results())


def test_sign_test():
    assert A.sign_p(0, 0) == 1.0 and A.sign_p(5, 5) == 1.0 and A.sign_p(6, 0) == pytest.approx(0.03125) and A.sign_p(5, 0) > 0.05


def test_an_incomplete_run_gets_no_judgement(tmp_path, capsys):
    f = tmp_path / "x.jsonl"
    full = dict(row(), set="goal", i=0, pose="gyro", down=None, wrong_set_down=False, help=False, reason="DONE", steps=5, grip=[0, 0, 0])
    f.write_text(json.dumps(full) + "\n", encoding="utf-8")
    assert not A.report([f], [f]) and "NOT COMPLETE" in capsys.readouterr().out
