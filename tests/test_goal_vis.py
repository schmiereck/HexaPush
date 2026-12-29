"""The rules of bench/goal_vis.py, on made-up results."""
import pytest

from bench import goal_vis as V


def rows(solved=0.6, pose=6.0, goal=None):
    return {(s, i): dict(set=s, i=i, code="c", solved=i < n * (goal if goal is not None and s == "goal" else solved), wrong_set_down=False,
                         pose_med_cm=pose, down={"pose_cm": pose}) for s, n in V.SETS.items() for i in range(n)}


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
