"""bench/llm_sim: the bench itself, without an LLM. The robot is the simulated one behind a real CommandLink, or a stand-in for its link."""

import json
import threading

import pytest

from bench.llm_dry import CASES, NEXT, converse, in_short, misunderstood
from bench.llm_sim import LinkRobot, SimRobot, right_commands, run_sim_case
from robot.planner.command_link import CommandLink
from sim.rl_push_env_v2 import RLPushEnvV2
from tests.test_rl_push_env_v2 import noise_file

T = "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>"
GRAB, RELEASE, ORIENT = "<GRAB <can red _ _ _ _> _ _>", "<RELEASE _ _ _>", "<ORIENT _ _ _>"


def case(name):
    return next(c for c in CASES if c.name == name)


class Script:
    """Answers with the given command lists, then is finished."""

    def __init__(self, *lists):
        self.lists = list(lists)

    def __call__(self, talk):
        return json.dumps({"commands": self.lists.pop(0) if self.lists else [], "say": ""})


@pytest.fixture(scope="module")
def env():
    from robot.planner.rl_push import load_rl_checkpoint
    from robot.profile import live_defaults
    path = live_defaults("robot_v4")["rl_weights"]
    try:
        net, _ = load_rl_checkpoint(path)
    except OSError:
        pytest.skip("RL weights not here")
    e = RLPushEnvV2(noise_file(), net=net, tasks="deliver", profile="robot_v4", carrying_scale=None, lying_p=0.0, lost_alarm="ask")
    yield e
    e.close()


def test_right_commands_bring_the_can_to_the_goal_over_the_link(env):
    r = run_sim_case(env, case("t01"), 0, right_commands(case("t01")))
    assert r["ok"] and not r["wrong"] and r["moved_cm"]["red"] > 50


def test_the_truth_counts_not_the_report(env):
    c = case("t01")
    sim = SimRobot(env, c, 0)
    r = LinkRobot(sim.url)
    try:
        d = converse(r, c.text, right_commands(c))
        assert d["end"] == "finished" and sim.judge() == []
        env.cans[0] = (0.3, 0.2)                                # somebody takes it away: the robot does not know
        assert sim.judge() == ["red is not where it should be"]
    finally:
        r.end()
        sim.thread.join(10)


def test_doing_nothing_solves_nothing_and_a_bad_sentence_changes_nothing(env):
    assert run_sim_case(env, case("t01"), 0, Script())["wrong"] == ["red is not where it should be"]
    r = run_sim_case(env, case("t01"), 0, Script(["<GRAB red>"]))
    assert len(r["bad_sentence"]) == 1 and r["moved_cm"]["red"] == 0.0


def test_the_can_is_held_at_the_start_when_the_case_says_so(env):
    c = next(c for c in CASES if c.held and not c.faults)
    sim = SimRobot(env, c, 1)
    r = LinkRobot(sim.url)
    try:
        assert r.last["held"] == c.held == r.status()["held"]
    finally:
        r.end()
        sim.thread.join(10)


def test_done_counts_only_the_last_command_list_and_hides_what_the_robot_repaired():
    link = CommandLink(0, wait_sec=30.0)
    base = dict(held=None, pose=[0.0, 0.0, 0.0], cans={})
    link.publish(state="running", index=1, failed=None, log=[[0, "<DONE _ _>"]], **base)

    def robot():
        link.wait(lambda cmds, **k: None)
        link.publish(state="running", index=3, failed="lost", held=None, pose=[0.0, 0.0, 0.0], cans={"red": [0.3, 0.1]},
                     log=[[0, "<DONE _ _>"], [1, "<RUNNING _ _>"], [2, "<DONE _ _>"], [3, "<FAILED lost _>"], [4, "<DONE _ _>"], [5, "<FAILED lost _>"]])
        link.wait(lambda cmds, **k: None)
    t = threading.Thread(target=robot, daemon=True)
    t.start()
    r = LinkRobot(f"http://127.0.0.1:{link.port}")
    r.command([GRAB, T, RELEASE])
    s = r.status()
    assert s["done"] == 2 and s["failed"] == "lost"
    assert s["reports"] == ["<DONE _ _>", "<DONE _ _>", "<FAILED lost _>"]
    assert len(s["cans"]) == 1 and s["cans"][0].startswith("<IS <can red ")
    r.end()
    t.join(10)
    link.close()


def ask_after(ask, sent, failed, done, held=None):
    """What the reference sends after this answer of the robot."""
    text = in_short(sent, dict(reports=[], failed=failed, held=held, cans=[], done=done))
    return json.loads(ask([{"role": "system", "content": ""}] + [{"role": "user", "content": text}] * 3))["commands"]


def test_reference_follows_the_advice():
    ask = right_commands(case("t01"))
    first = json.loads(ask([{}, {"content": "Human: ..."}]))["commands"]
    assert first == [GRAB, T, RELEASE]
    assert ask_after(ask, first, "lost", 1) == first                         # grab again, then the rest
    assert ask_after(ask, first, "not_found", 0) == [ORIENT] + first
    assert ask_after(ask, first, "unreachable", 1, held="red") == [T, RELEASE]
    assert ask_after(ask, [ORIENT, T, RELEASE], "precondition", 1) == first  # slipped out while turning, GRAB was not in the last list
    assert ask_after(ask, first, "ambiguous", 1) == []
    assert ask_after(ask, first, None, 3) == []


def test_reference_goes_back_to_the_grab_of_the_same_can():
    c = case("t07")                                                          # two cans
    ask = right_commands(c)
    first = json.loads(ask([{}, {"content": ""}]))["commands"]
    second = [i for i, t in enumerate(first) if t.startswith("<GRAB ")][1]
    assert ask_after(ask, first, "lost", second + 1) == first[second:]


@pytest.mark.parametrize("held, command, advice", [(None, T, "lost"), (None, RELEASE, "lost"), ("red", GRAB, None)])
def test_an_unnoticed_loss_gets_the_advice_to_grab_again(held, command, advice):
    text = in_short([command], dict(reports=[], failed="precondition", held=held, cans=[], done=0))
    assert (NEXT["lost"] in text) == (advice == "lost")


@pytest.mark.parametrize("c", [c for c in CASES if c.good], ids=lambda c: c.name)
def test_right_answers_are_understood(c):
    assert misunderstood(c, [t for g in c.good for t in g]) == []            # good: one answer after the other


def test_orders_are_judged_apart_from_the_driving():
    t01, avoid = case("t01"), case("t05")                                    # t05: red to goal A, yellow must not be touched
    named = T.replace("<TRANSPORT _ ", "<TRANSPORT <can red _ _ _ _> ")
    assert misunderstood(t01, [GRAB, named, RELEASE]) == []                  # naming the held can is fine
    assert misunderstood(t01, [GRAB, T.replace("goal _ A", "goal _ B"), T]) == []        # corrected later
    assert misunderstood(t01, [GRAB, T.replace("goal _ A", "goal _ B")]) == ["red brought to another place"]
    assert misunderstood(t01, []) == ["red never brought anywhere"]
    assert misunderstood(avoid, [GRAB, T]) == ["yellow not named as avoid"]
    assert misunderstood(case("e05"), [GRAB, T]) == ["red brought away unasked"]


def test_cans_not_seen_yet_are_not_an_empty_list():
    class Blind:
        def status(self):
            return dict(reports=[], failed=None, held=None, cans=[], done=0)
    assert '"cans": "not seen yet"' in converse(Blind(), "x", Script())["talk"][0]["content"]
