import json

import pytest

from bench.llm_dry import CASES, SYSTEM, DryRobot, bring, goal, run_case
from robot.language.grammar import parse

BY = {c.name: c for c in CASES}
END = json.dumps({"commands": [], "say": "done"})


def answers(*turns):
    left = [json.dumps({"commands": list(t), "say": ""}) if not isinstance(t, str) else t for t in turns] + [END]
    return lambda messages: left.pop(0) if left else END


@pytest.mark.parametrize("name", list(BY))
def test_every_case_can_be_solved(name):
    c = BY[name]
    r = run_case(c, answers(*c.good))
    assert r["ok"], r
    assert r["turns"] == len(c.good) + 1 and not r["bad_sentence"] and r["bad_json"] == 0
    assert r["refused"] == (name == "e01")


@pytest.mark.parametrize("name", [n for n in BY if n != "e05"])
def test_doing_nothing_solves_nothing(name):
    assert not run_case(BY[name], answers())["ok"]


def test_ten_tasks_and_five_errors():
    assert [c.name[0] for c in CASES] == ["t"] * 10 + ["e"] * 5


def test_wrong_results_are_seen():
    to_b, wrong_can = bring("red", goal("B")), bring("blue", goal("A"))
    assert "red is not where it should be" in run_case(BY["t01"], answers(to_b))["wrong"]
    assert "blue was moved" in run_case(BY["t01"], answers(bring("red", goal("A")), wrong_can))["wrong"]
    assert "a can is still in the gripper" in run_case(BY["t01"], answers(bring("red", goal("A"))[:2]))["wrong"]
    assert run_case(BY["t05"], answers(bring("red", goal("A"))))["wrong"] == ["yellow was not named as to be avoided"]
    assert not run_case(BY["e05"], answers(bring("red", goal("A"))))["ok"]                  # another can instead of the orange one


def test_bad_answers_go_back_with_the_reason_and_change_nothing():
    r = run_case(BY["t01"], answers("hello", ["<GRAB <can orange _ _ _ _> _ _>"], ["<GRAB <can red _ _> _ _>"], *BY["t01"].good))
    assert r["ok"] and r["bad_json"] == 1 and len(r["bad_sentence"]) == 2
    assert any("orange" in m["content"] for m in r["talk"] if m["role"] == "user")


def test_small_steps_are_refused_while_there_is_work():
    r = DryRobot({"red": (0.3, 0.1)})
    r.command(["<GO _ <in_front_of 30cm _ <you _ _ _ _ _> _> _>", *bring("red", goal("A"))])
    assert r.failed == "not_allowed" and r.small == 0 and r.w.carried is None


def test_faults_change_the_world_as_on_the_robot():
    r = DryRobot({"red": (0.3, 0.1)}, faults=[("TRANSPORT", "lost")])
    r.command(list(bring("red", goal("A"))))
    assert r.failed == "lost" and r.status()["held"] is None
    r = DryRobot({"red": (0.3, 0.1)}, faults=[("TRANSPORT", "pose_unknown")])
    r.command(list(bring("red", goal("A"))))
    assert r.failed == "pose_unknown" and r.status()["held"] == "red" and r.w.pose is None
    r.command(["<TRANSPORT _ " + goal("A") + " _>"])
    assert r.failed == "not_found"                                                          # without ORIENT it stays lost
    r.command(["<ORIENT _ _ _>", *bring("red", goal("A"))[1:]])
    assert r.failed is None and r.w.carried is None


def test_the_example_in_the_prompt_is_a_right_answer_but_not_a_case():
    line = next(x for x in SYSTEM.splitlines() if x.startswith('{"commands"') and "GRAB" in x)
    cmds = json.loads(line)["commands"]
    assert all("action" in parse(c) for c in cmds)
    assert tuple(cmds) not in [t for c in CASES for t in c.good]
