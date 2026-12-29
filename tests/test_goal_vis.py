"""The rules of bench/goal_vis.py, on made-up results."""
import math

import pytest

from bench import goal_vis as V


def rows(solved=0.6, pose=6.0, goal=None):
    return {(s, i): dict(set=s, i=i, code="c", solved=i < n * (goal if goal is not None and s == "goal" else solved), wrong_set_down=False,
                         pose_cm_med=pose, down={"pose_cm": pose}) for s, n in V.SETS.items() for i in range(n)}


@pytest.mark.parametrize("new, accepted", [
    (rows(pose=5.0), True),
    (rows(), False),                            # position the same
    (rows(pose=7.0, solved=0.7), False),        # position worse
    (rows(pose=5.0, solved=0.5), False),        # fewer solved
    (rows(pose=5.0, solved=0.8, goal=0.5), False),      # more solved, but not at the goals
])
def test_all_three_rules_have_to_be_passed(new, accepted):
    assert V.judge(rows(), new) == accepted


def test_no_judgement_on_a_part_or_on_different_robots():
    old, new = rows(), rows(pose=5.0)
    assert not V.judge({k: v for k, v in old.items() if k[1]}, {k: v for k, v in new.items() if k[1]})
    new["goal", 0]["code"] = "d"
    assert not V.judge(old, new)
    assert not V.judge(*({k: v for k, v in x.items() if k[0] == "free"} for x in (rows(), rows(pose=5.0))))


def test_a_goal_head_has_to_solve_clearly_more_free_targets():
    old, shift = rows(), lambda n: rows(solved=0.6 + n / 120)
    assert V.judge_head(old, shift(12), old, old)
    assert not V.judge_head(old, shift(11), old, old)
    assert not V.judge_head(old, shift(12), old, rows(goal=0.5))
    mixed = shift(12)                                       # 12 more, but by chance: many lost as well
    for i in range(20):
        mixed["free", i]["solved"], mixed["free", 90 + i]["solved"] = False, True
    assert not V.judge_head(old, mixed, old, old)
    assert not V.judge_head(old, {k: v for k, v in shift(12).items() if k != ("free", 3)}, old, old)


def test_shrunk_sighting():
    rel, seen = (0.6, 0.0), (0.8 * math.cos(0.2), 0.8 * math.sin(0.2))
    same, b = V.shrunk(rel, seen, 10.0, 1.27, (1.0, 1.0))
    assert same == pytest.approx(seen) and b == pytest.approx(10.0)
    p, b = V.shrunk(rel, seen, 10.0, 1.27, (0.7, 0.5))
    assert math.hypot(*p) == pytest.approx(0.7) and math.atan2(p[1], p[0]) == pytest.approx(0.14)
    assert b * 1.27 == pytest.approx(0.7 * 12.7)            # what the filter uses is shrunk, after its factor
    p, _ = V.shrunk((-0.6, 0.01), (-0.6, -0.01), None, 1.0, (0.0, 0.0))     # over the back, not the long way round
    assert p == pytest.approx((-0.6, 0.01), abs=1e-3)
