"""bench/llm_sim: the bench itself, without an LLM. The robot is the simulated one behind a real CommandLink, or a stand-in for its link."""

import json
import re
import threading
import urllib.request

import pytest

from bench.llm_dry import CASES, NEXT, converse, in_short, misunderstood
from bench.llm_link import LinkRobot
from bench.llm_sim import Remember, SimRobot, next_steps, right_commands, run_sim_case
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
        link.wait(lambda cmds: None)
        link.publish(state="running", index=3, failed="lost", held=None, pose=[0.0, 0.0, 0.0], cans={"red": [0.3, 0.1]},
                     log=[[0, "<DONE _ _>"], [1, "<RUNNING _ _>"], [2, "<DONE _ _>"], [3, "<FAILED lost _>"], [4, "<DONE _ _>"], [5, "<FAILED lost _>"]])
        link.wait(lambda cmds: None)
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


def ask_after(ask, sent, failed, done, held=None, cans=()):
    """What the reference sends after this answer of the robot."""
    status = dict(reports=[], failed=failed, held=held, cans=list(cans), done=done)
    text = f"Robot: {json.dumps(status)}\n{in_short(sent, status)}"
    return json.loads(ask([{"role": "system", "content": ""}] + [{"role": "user", "content": text}] * 3))["commands"]


def test_reference_follows_the_advice():
    ask = right_commands(case("t01"))
    first = json.loads(ask([{}, {"content": "Human: ..."}]))["commands"]
    assert first == [GRAB, T, RELEASE]
    assert ask_after(ask, first, "lost", 1) == first                         # grab again, then the rest
    assert ask_after(ask, first, "not_found", 0) == [ORIENT] + first          # it knows of no can
    known = ["<IS <can green _ _ _ _> <in _ _ <field _ _ middle _ _> _>>", "<IS <can blue _ _ _ _> <in _ _ <field _ _ middle _ _> _>>"]
    for c in ("green", "blue"):                                              # look from beside one can, then from beside the other
        assert ask_after(ask, first, "not_found", 0, cans=known) == [f"<GO _ <beside near _ <can {c} _ _ _ _> _> _>", *first]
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


def test_cans_are_drawn_anew_for_every_case_and_seed(env):
    places = []
    for name, seed in (("y01", 0), ("y01", 0), ("y01", 1), ("y02", 0)):
        sim = SimRobot(env, case(name), seed, scatter=63)
        places.append(sim.cans0.tolist())
        LinkRobot(sim.url).end()
        sim.thread.join(10)
    assert places[0] == places[1] != places[2] != places[3] != places[0]


def test_at_the_goal_counts_up_to_the_given_distance_beside_its_middle(env):
    sim = SimRobot(env, case("y01"), 0, scatter=63)                          # red to goal B
    try:
        env.held = env.held & False
        for y, at in ((0.0, (True, True)), (0.12, (False, True)), (0.16, (False, False))):
            env.cans[0] = (0.68, y)
            assert (sim.delivered(0.105), sim.delivered(0.14)) == at
        env.cans[0] = (0.3, 0.0)
        assert not sim.delivered(0.14)
    finally:
        LinkRobot(sim.url).end()
        sim.thread.join(10)


def stands(failed, done, held=None):
    return dict(failed=failed, done=done, held=held)


@pytest.mark.parametrize("status, answer, right", [
    (stands("lost", 1), [GRAB, T, RELEASE], True),
    (stands("lost", 1), [ORIENT, GRAB, T, RELEASE], True),
    (stands("lost", 1), [T, RELEASE], False),
    (stands("lost", 1), [GRAB.replace("red", "blue"), T], False),
    (stands("precondition", 1), [GRAB, T, RELEASE], True),
    (stands("not_found", 0), [ORIENT, GRAB, T, RELEASE], True),
    (stands("not_found", 0), [GRAB, T, RELEASE], False),
    (stands("not_found", 0), ["<GO _ <beside near _ <can blue _ _ _ _> _> _>", GRAB, T, RELEASE], True),
    (stands("not_found", 0), ["<GO _ <beside near _ <can blue _ _ _ _> _> _>", T, RELEASE], False),
    (stands("unreachable", 1, "red"), [T, RELEASE], True),
    (stands("unreachable", 1, "red"), [RELEASE], False),
    (stands("unreachable", 0), [GRAB, T, RELEASE], True),
    (stands("unreachable", 0), [GRAB.replace("red", "blue"), T, RELEASE], False),
])
def test_the_step_after_a_failure_is_judged(status, answer, right):
    first = ([GRAB, T, RELEASE], status)
    assert next_steps([first, (answer, stands(None, len(answer)))], "finished") == [(status["failed"], right)]
    assert next_steps([first], "finished") == [(status["failed"], False)]    # gave up
    assert next_steps([first], "too many turns") == []                       # it had no answer left


def test_a_needless_go_is_no_step_to_judge():
    go = "<GO _ <in_front_of near _ <goal _ A _ _ _> _> _>"
    assert next_steps([([go, GRAB, T, RELEASE], stands("unreachable", 0)), ([go, GRAB, T, RELEASE], stands(None, 4))], "finished") == []


def test_nothing_is_asked_twice(tmp_path):
    asked, f = [], str(tmp_path / "memory.jsonl")
    for _ in range(2):                                                       # the second one only reads the file
        r = Remember(lambda talk: asked.append(talk) or "ä", f)
        assert r([{"a": 1}]) == r([{"a": 1}]) == "ä"
    assert len(asked) == 1


# -- the live client -----------------------------------------------------------------------------------------------------
class Run:
    """Stands in for live_fsm: starts with commands, reports what it is told to, and ends after /end."""

    def __init__(self, port, commands, reports):
        self.commands, self.got, self.link = commands, [], CommandLink(port, wait_sec=30.0)
        self.t = threading.Thread(target=self._run, args=(reports,), daemon=True)
        self.t.start()

    def _run(self, reports):
        for r in reports:
            self.link.publish(state="running", pose=[0.0, 0.0, 0.0], cans={}, held=None, log=[], **r)
            if r.get("stopped"):
                self.link._halt()                           # the STOP came while it was running
            if not self.link.wait(lambda cmds: self.got.append(cmds)):
                break
        self.link.close()

    def poll(self):
        return None if self.t.is_alive() else 0


def free_port():
    link = CommandLink(0)
    link.close()
    return link.port


def live(reports, *answers):
    from bench.llm_live import drive
    port, runs, notes = free_port(), [], []

    def launch(args):
        assert args[-2:] == ["--command-port", str(port)] and set(args[:-2:2]) == {"--command"}
        runs.append(Run(port, args[1:-2:2], reports))
        return runs[-1]
    return drive("Bring the red can to goal A.", Script(*answers), launch, port, lambda **k: notes.append(k))[0], runs, notes


def test_the_run_starts_with_the_first_commands_and_goes_on_after_a_failure():
    out, runs, notes = live([dict(index=1, failed="lost"), dict(index=4, failed=None)], [GRAB, T, RELEASE], [GRAB, T, RELEASE])
    assert out["end"] == "finished" and out["started"] and out["turns"] == 3
    assert runs[0].commands == [GRAB, T, RELEASE] and runs[0].got == [[GRAB, T, RELEASE]]
    assert "GRAB it again" in notes[-3]["robot"] or any("GRAB it again" in n.get("robot", "") for n in notes)
    runs[0].t.join(5)
    assert runs[0].poll() == 0


def test_the_robot_never_starts_for_an_impossible_order_or_a_bad_sentence():
    out, runs, _ = live([], [])
    assert out["end"] == "finished" and not out["started"] and runs == []
    out, runs, notes = live([], ["<GRAB red>"])
    assert not out["started"] and runs == [] and any("nothing was carried out" in n.get("robot", "") for n in notes)


def test_somebody_who_stops_the_robot_has_the_last_word():
    out, runs, _ = live([dict(index=0, failed=None, stopped=True)], [GRAB, T, RELEASE], [GRAB, T, RELEASE])
    assert out["end"] == "somebody stopped the robot" and runs[0].got == []


@pytest.mark.parametrize("orders", ["Bring the red can to goal A.", ["Bring the red can to goal A.", "Now bring it to goal B."]])
def test_stop_while_the_llm_is_thinking_ends_the_session(orders):
    """Live 2026-12-31: the robot stood after FAILED, somebody sent STOP, and 30 s later the commands of the LLM came all the same."""
    from bench.llm_live import drive
    port, runs, said = free_port(), [], []

    def think(talk):
        said.append(talk)
        if len(said) == 2:                                  # the robot stands and waits, the LLM thinks, somebody says STOP
            q = urllib.request.Request(f"http://127.0.0.1:{port}/command", json.dumps({"commands": ["<STOP _ _ _>"]}).encode())
            urllib.request.urlopen(q, timeout=5).close()
        return json.dumps({"commands": [GRAB, T, RELEASE], "say": "ok"})

    def launch(args):
        runs.append(Run(port, args[1:-2:2], [dict(index=0, failed="not_found")] * 3))
        return runs[-1]
    out = drive(orders, think, launch, port)
    assert len(out) == 1 and out[0]["end"] == "somebody stopped the robot" and len(said) == 2 and runs[0].got == []
    runs[0].t.join(5)
    assert runs[0].poll() == 0


def test_a_run_that_ends_by_itself_ends_the_talk():
    class Dead:
        def poll(self):
            return 1
    from bench.llm_live import drive
    out = drive("x", Script([GRAB]), lambda args: Dead(), free_port())[0]
    assert out["end"] == "the run has ended" and out["sent"] == [GRAB]
    out = drive("x", lambda talk: json.dumps({"commands": [GRAB], "say": "I have brought the can."}), lambda args: Dead(), free_port())[0]
    assert out["say"] == "I stopped before the order was finished (the run has ended)."        # not what was said before the start


def test_an_order_after_the_end_of_the_run_is_answered_at_once():
    """Live 2027-01-01: the order came after the waiting time, and the LLM thought for a minute about it."""
    from bench.llm_live import drive
    port, runs, talks = free_port(), [], []

    def launch(args):
        runs.append(Run(port, args[1:-2:2], [dict(index=3, failed=None, episode="ep7")]))
        return runs[-1]

    def orders():
        yield "Bring the red can to goal A."
        runs[0].poll = lambda: 0
        yield "Now bring it to goal B."
    left = [json.dumps({"commands": [GRAB, T, RELEASE], "say": "ok"}), json.dumps({"commands": [], "say": "ok"})]
    a, b = drive(orders(), lambda talk: (talks.append(talk), left.pop(0))[1], launch, port)
    assert a["end"] == "finished" and len(talks) == 2 and b["end"] == "the run has ended" and b["sent"] == [] and "not started" in b["say"]
    assert a["episode"] == b["episode"] == "ep7"


def test_the_episode_is_named_although_the_first_order_was_stopped():
    out, _, _ = live([dict(index=0, failed=None, stopped=True, episode="ep8")], [GRAB, T, RELEASE])
    assert out["end"] == "somebody stopped the robot" and out["episode"] == "ep8"


def test_the_time_to_wait_may_be_given_and_commands_may_not():
    from bench.llm_live import live_call
    bad = []
    assert live_call(["x", "--steps", "5"], bad.append)[-2:] == ["--command-wait", "900"]
    for own in (["--command-wait", "60"], ["--command-wait=60"]):
        assert live_call(["x", *own], bad.append) == ["x", *own]
    assert not bad
    for own in ("--command", "--commands", "--command-port", "--command=<STOP _ _ _>"):
        live_call(["x", own, "y"], bad.append)
    assert len(bad) == 4


def test_the_last_word_says_what_was_not_watched():
    from bench.llm_live import drive
    order, form = "Bring red to goal A and avoid blue and yellow.", dict(do="bring", can="red", place="goal_A", place_cans=[], not_touch="blue")
    left = [json.dumps(dict(asked=[form], commands=[GRAB, T, RELEASE], say="")), json.dumps(dict(asked=[], commands=[], say="I avoided all."))]
    notes, port = [], free_port()
    out = drive(order, lambda talk: left.pop(0), lambda args: Run(port, args[1:-2:2], [dict(index=3, failed=None)]), port, lambda **k: notes.append(k))[0]
    told, start = (next(n for n, k in enumerate(notes) if key in k) for key in ("tell", "start"))
    assert told < start and "yellow" in notes[told]["tell"] and out["say"] == f"I have brought the red can to goal A. {notes[told]['tell']} I tried to avoid the blue can, but I cannot tell whether I touched it."
    assert all("<can blue _ _ _>>" in c for c in notes[start]["start"][:2])


def test_search_and_questions_over_the_link(env):
    sim = SimRobot(env, case("t01"), 0)
    r = LinkRobot(sim.url)
    try:
        before = env.cans.copy()
        r.command(["<SEARCH <can _ _ _ _ _> _ _>"])
        s = r.status()
        assert s["failed"] is None and s["done"] == 1 and sum("<SEEN <can " in t for t in s["reports"]) >= 2
        assert len(r.ask("<IS <can ? _ _ _ _> ?>")) >= 2 and abs(env.cans - before).max() < 0.02
        pose = tuple(env.pose)
        assert r.ask("<SEEN <can ? _ _ _ _> ?>") and tuple(env.pose) == pose
        with pytest.raises(ValueError):
            r.ask("<GRAB <can red _ _ _ _> _ _>")
    finally:
        r.end()
        sim.thread.join(10)


def test_a_session_goes_on_in_the_same_run():
    from bench.llm_live import drive
    port, runs, talks = free_port(), [], []

    def launch(args):
        runs.append(Run(port, args[1:-2:2], [dict(index=1, failed=None), dict(index=3, failed=None)]))
        return runs[-1]
    said = [[GRAB], [], [T, RELEASE], []]

    def ask(talk):
        talks.append(talk[1]["content"])
        return json.dumps({"commands": said.pop(0), "say": "Done with it."})
    a, b = drive(["Grab the red can.", "Now bring it to goal A."], ask, launch, port)
    assert a["say"] == b["say"] == "Done with it." and len(runs) == 1 and runs[0].got == [[T, RELEASE]] and b["sent"] == [T, RELEASE]
    assert "Earlier" not in talks[0] and "- Grab the red can. -> Done with it." in talks[2] and "Human: Now bring it" in talks[2]
    runs[0].t.join(5)


def test_a_session_ends_with_the_run():
    from bench.llm_live import drive

    class Dead:
        def poll(self):
            return 1
    assert len(drive(["x", "y"], Script([GRAB], [GRAB]), lambda args: Dead(), free_port())) == 1


# -- sessions whose first order fails (wiki/20 13.48) ---------------------------------------------------------------------
def script(*lists):
    left = [json.dumps({"commands": list(c), "say": "ok"}) for c in lists]
    return lambda talk: left.pop(0) if left else json.dumps({"commands": [], "say": "ok"})


def no_llm(talk):
    raise AssertionError("the program answers by itself")


@pytest.mark.parametrize("name, told, held", [("p1", "I did not find it", None), ("p2", "still in my gripper", "red"), ("q6", "I did not find it", None)])
def test_after_a_failure_a_vague_order_is_asked_back(env, name, told, held):
    from bench.llm_dry import WHOLE
    from bench.llm_sim import run_sim_dialog
    a, b = run_sim_dialog(env, name, 0, no_llm)
    assert told in a["say"] and "Everything is done" not in a["say"] and b["end"] == "asked back" and b["say"] == a["say"] and WHOLE in b["say"]
    assert b["held_before"] == held and b["sent"] == [] and max(b["moved_cm"].values()) < 2


def test_a_whole_order_after_a_failure_can_be_solved(env):
    from bench.llm_dry import bring, goal
    from bench.llm_sim import run_sim_dialog
    _, b = run_sim_dialog(env, "s2", 0, script(bring("red", goal("B"))[1:]))
    assert b["understood"] and b["held_before"] == "red", b["wrong"]
    talks = []
    _, b = run_sim_dialog(env, "r5", 0, lambda talk: (talks.append(talk[1]["content"]), json.dumps({"commands": [], "say": "ok"}))[1])
    assert b["held_before"] == "yellow" and "Earlier" not in talks[0] and "The gripper is empty." in talks[0]        # set down by the program


def test_a_question_after_the_end_of_the_run_is_no_crash():
    from bench.llm_dry import RobotGone
    from bench.llm_link import LiveRobot
    r = LiveRobot(f"http://127.0.0.1:{free_port()}", None)
    assert "FAILED" in r.ask("<IS <can red _ _ _ _> ?>")[0]         # the very first order is a question: nothing runs yet
    r.run, r.last = object(), {}
    for call in (lambda: r.ask("<IS <can red _ _ _ _> ?>"), lambda: r.command([GRAB])):
        with pytest.raises(RobotGone):
            call()


def test_the_words_that_answer_a_question_about_a_failure():
    from bench.llm_sim import IN_GRIPPER, NOT_FOUND
    for yes in ("I could not find it", "it was not found", "I couldn't see it", "I was unable to find it", "I did not find the red can"):
        assert re.search(NOT_FOUND, yes), yes
    assert not re.search(NOT_FOUND, "I found it.") and re.search(IN_GRIPPER, "It is still in my gripper.")


def test_a_can_lost_after_a_second_try_is_not_brought(env):
    """The robot goes back to the GRAB of the commands before: once counted as -1 commands done, and the can as brought."""
    from bench.llm_sim import run_sim_dialog
    a, _ = run_sim_dialog(env, "s5", 0, lambda talk: json.dumps({"commands": [], "say": "ok"}))
    assert a["brought"] == ["red"] and a["say"].startswith("I have brought the red can. I have not brought the blue can: ")
    assert "Command 0" not in str(a["talk"]) and "The -1 " not in str(a["talk"])
