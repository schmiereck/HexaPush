import numpy as np

from bench.teacher_gentle import once_more
from bench.teacher_skill import ARM, both, differences, judge, picked, there
from tests.test_world_62 import env


def row(kind, i, arm, true, cm, rep=1):
    return dict(kind=kind, i=i, arm=arm, true=true, cans_cm=cm, things_cm=0.0, rep=rep)


def test_only_scenes_the_teacher_did_well_are_picked():
    rows = [row("plain", 0, ARM, True, 1), row("plain", 1, ARM, True, 9), row("things", 2, ARM, False, 0), row("plain", 1, "net", True, 0), row("hidden", 3, ARM, True, 0)]
    assert picked(rows) == ([("plain", 0)], [("plain", 1), ("things", 2)])


def test_rule():
    rows = [row("plain", i, a, True, 0 if a == ARM or i < 5 else 20, r) for i in range(20) for a in (ARM, "net") for r in (1, 2)]
    s = [("plain", i) for i in range(20)]
    t, b = differences(rows, s, there), differences(rows, s, both)
    assert t.mean() == 0 and b.mean() == 75 and judge(t, b)
    assert not judge(t - 5.1, b) and not judge(t, np.full(20, 14.9)) and not judge(t, np.r_[np.full(3, 100.0), np.zeros(17)])


def test_once_more_is_the_same_scene_with_new_errors():
    e, got = env(foreign=(2, 2), see_things=True, max_steps=12), []
    for rep in (0, 1, 1, 2):
        if rep:
            once_more(e, 5, rep)
        _, info = e.reset(5)
        start = e.cans0.copy(), e.foreign0.copy(), e.slip, e.gyro_sd, e.percept.scale, e.noise_i
        while not e.done:
            _, _, _, info = e.step(1 if info["legal_mask"][1] else 3)
        got.append((start, e.pose.copy()))
    for s, _ in got[1:]:
        assert all(np.array_equal(x, y) for x, y in zip(s, got[0][0]))
    assert np.array_equal(got[1][1], got[2][1])
    assert not np.array_equal(got[0][1], got[1][1]) and not np.array_equal(got[1][1], got[3][1])
    e.close()
