from bench.search_places import judge, scene
from sim.rl_push_env_v2 import _hidden


def rows(won, lost, n=100):
    return {("hidden", "gyro", "places"): {i: dict(solved=i < won) for i in range(n)}, ("hidden", "gyro", "today"): {i: dict(solved=won <= i < won + lost) for i in range(n)}}


def test_rule():
    assert judge(rows(15, 2), "hidden", "gyro")[0]
    assert not judge(rows(9, 0), "hidden", "gyro")[0] and not judge(rows(40, 29), "hidden", "gyro")[0]
    swap = lambda r: {("normal", *k[1:]): v for k, v in r.items()}
    assert judge(swap(rows(0, 2)), "normal", "gyro")[0] and not judge(swap(rows(0, 3)), "normal", "gyro")[0]


def test_scenes():
    for i in range(12):
        h, n = scene("hidden", i), scene("normal", i)
        assert _hidden(h, h["task"] // 2) and not _hidden(n, n["task"] // 2)
    assert scene("normal", 99) and scene("hidden", 3) == scene("hidden", 3)
