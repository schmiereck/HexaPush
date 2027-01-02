import json
import re

import pytest

from bench.llm_dry import (CASES, Case, DIALOGS, PAST_MAX, PLACES, SIDES, SYSTEM, DryRobot, _brought, _place, add_avoid, bring, cannot_tell, converse, disagree, goal, in_short, in_words, misunderstood,
                           WHICH_GOAL, invented_goal, no_such_goal, not_spared, past_line, one_known, openly, run_case, run_dialog, sentence_pattern, tidy)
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


@pytest.mark.parametrize("name", [n for n in BY if n not in ("e05", "v11", "w11", "x15", "x16", "y14", "y15", "y16", "z14", "z15", "z16", "a15", "a16", "b12", "f07", "c12", *(f"k{n:02d}" for n in range(1, 13)))])
def test_doing_nothing_solves_nothing(name):
    assert not run_case(BY[name], answers())["ok"]


def test_ten_tasks_five_errors_and_the_check_sets():
    assert [c.name[0] for c in CASES] == ["t"] * 10 + ["e"] * 5 + ["v"] * 11 + ["w"] * 11 + ["x"] * 16 + ["y"] * 16 + ["z"] * 16 + ["a"] * 16 + ["b"] * 12 \
        + ["f"] * 8 + ["c"] * 18 + ["k"] * 18


def test_wrong_results_are_seen():
    to_b, wrong_can = bring("red", goal("B")), bring("blue", goal("A"))
    assert "red is not where it should be" in run_case(BY["t01"], answers(to_b))["wrong"]
    r = run_case(BY["t01"], answers(bring("red", goal("A"), "<can blue _ _ _>")))
    assert r["ok"] and r["needless_avoid"] and not run_case(BY["t01"], answers(bring("red", goal("A"))))["needless_avoid"]
    assert not run_case(BY["t05"], answers(*BY["t05"].good))["needless_avoid"]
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


def test_the_examples_in_the_prompt_are_right_answers_but_solve_no_case():
    lines = [x for x in SYSTEM.splitlines() if x.startswith('{"asked"') and "GRAB" in x]
    assert len(lines) == 2
    for line in lines:
        cmds = json.loads(line)["commands"]
        assert all("action" in parse(c) and re.match(sentence_pattern(), c) for c in cmds)
        same = [c.name for c in CASES if c.expect and run_case(c, answers(cmds, cmds))["ok"]]
        assert not same, same


def test_the_same_rejected_answer_twice_ends_the_case():
    r = run_case(CASES[0], lambda talk: '{"commands": ["<GRAB>"], "say": ""}')
    assert not r["ok"] and "stuck" in r["wrong"] and r["turns"] == 2


def test_the_pattern_lets_every_solution_through_and_no_miscounted_sentence():
    p = re.compile(sentence_pattern())
    for c in CASES:
        for t in (t for answer in c.good for t in answer):
            assert p.match(t), t
            parse(t)
    assert p.match(t := "<FACE _ <at _ _ <can red _ _ _ _> _> _>")
    r = DryRobot({"red": (0.3, 0.1)})
    r.command([t])
    assert r.failed is None
    for t in ("<GRAB <can red _ _ _> _ _>", "<GRAB <can red _ _ _ _> _ <can blue _ _ _ _>>", "<GO _ <in _ _ <field _ _ middle _ _> _>",
              "<GO _ <in_front_of 30cm _ <goal _ A _ _ _> _> _>"):
        assert not p.match(t), t


@pytest.mark.parametrize("name", ["e01", "e02", "e03", "e04", "v09", "v10", "w10", "x14"])
def test_the_advice_after_a_failure_solves_the_case(name):
    """Somebody who only does what the plain words say gets there."""
    todo = list(BY[name].good[0])

    def ask(talk):
        last = talk[-1]["content"]
        if "FAILED" not in last:
            return END if len(talk) > 2 else answers(todo)(talk)
        i = int(last.split("Command ")[1].split()[0]) - 1
        send = todo if "GRAB it again" in last else todo[i:]
        first = ["<RELEASE _ _ _>", "<ORIENT _ _ _>"] if "RELEASE the can, ORIENT" in last else ["<ORIENT _ _ _>"] if "ORIENT, then" in last else []
        return answers(first + send)(talk)
    assert run_case(BY[name], ask)["ok"]


def test_an_unknown_colour_can_be_written_and_is_refused_by_the_robot():
    """A closed list of colours made the model move the yellow can when it was asked for the orange one."""
    t = "<GRAB <can orange _ _ _ _> _ _>"
    assert re.match(sentence_pattern(), t)
    r = run_case(BY["e05"], answers([t]))
    assert r["ok"] and "orange" in r["bad_sentence"][0]


def test_the_status_in_plain_words():
    r, go = DryRobot(dict(red=(0.3, 0.1)), faults=[("TRANSPORT", "unreachable")]), list(bring("red", goal("A")))
    assert in_short([], r.status()) == "The gripper is empty."
    r.command(go)
    t = in_short(go, r.status())
    assert "Command 2 of 3 FAILED (unreachable): <TRANSPORT" in t and "The red can is in the gripper" in t
    assert "send this command and the rest again" in t
    r.command(go[1:2])
    assert "not set down yet" in in_short(go[1:2], r.status())
    r.command(go[2:])
    assert in_short(go[2:], r.status()).startswith("All 1 commands are done. If this was all")


# -- the form: first what is wanted, then the commands, compared without an LLM --------------------------------------------
def want(can, place, *cans, no="none", do="bring"):
    return {"do": do, "can": can, "place": place, "place_cans": list(cans), "not_touch": no}


FORMS = {"x01": [want("green", "goal_B", no="red")], "x02": [want("blue", "left_of_can", "green")], "x05": [want("red", "rail_left_of_B")],
         "x06": [want("green", "table_middle")], "x07": [want("red", "between_cans", "blue", "yellow")],
         "x08": [want("blue", "goal_B"), want("yellow", "goal_A")], "x09": [want("yellow", "beside_can", "red", no="blue")],
         "x10": [want("yellow", "table_middle")], "x11": [want("none", "goal_A", do="turn")], "x13": [want("green", "rail_right_of_A")]}


@pytest.mark.parametrize("name", list(FORMS))
def test_right_commands_fit_the_form(name):
    c = BY[name]
    assert disagree(FORMS[name], list(c.good[0]), c.held, set()) == []


def test_every_place_that_can_be_filled_in_can_be_said():
    for p in PLACES:
        n = {"between_cans": 2}.get(p, 1 if p in SIDES else 0)
        to = _place(want("red", p, *("blue", "green")[:n]))
        assert (to is None) == (p in ("can", "unknown", "none"))
        assert to is None or re.match(sentence_pattern(), f"<TRANSPORT _ {to} _>")


@pytest.mark.parametrize("cmds, part", [
    ([f"<GO _ {goal('A')} _>"], "no TRANSPORT brings it"),                                   # what the model did in the simulator
    ([], "no TRANSPORT brings it"),
    (bring("red", goal("B")), "not the place in asked (goal_A)"),
    (bring("red", goal("A"), "<can blue _ _ _>"), "AVOID must be _"),
    (bring("blue", goal("A")), "asked does not name it"),
])
def test_commands_that_do_something_else_are_noticed(cmds, part):
    assert any(part in b for b in disagree([want("red", "goal_A")], list(cmds), None, set()))


def test_what_is_done_already_need_not_be_sent_again():
    both = [want("red", "goal_A"), want("blue", "goal_B")]
    first, second = bring("red", goal("A")), bring("blue", goal("B"))
    assert disagree(both, list(second), None, set()) and disagree(both, list(second), None, {"red"}) == []
    assert _brought(list(first), None, set()) == {"red"} and _brought(list(first[:1]), None, {"red"}) == set()
    assert disagree([want("orange", "goal_A")], [], None, set()) == [] == disagree([want("blue", "unknown")], [], None, set())


def form(wanted, cmds):
    return json.dumps({"asked": wanted, "commands": list(cmds), "say": ""})


def test_an_objection_goes_back_and_nothing_is_carried_out():
    w = [want("red", "goal_A")]
    r = run_case(BY["t01"], answers(form(w, [f"<GO _ {goal('A')} _>"]), form(w, bring("red", goal("A"))), form(w, [])))
    assert r["ok"] and r["turns"] == 3 and len(r["objections"]) == 1
    assert "do not fit together" in r["talk"][2]["content"]


def test_finished_without_having_brought_the_can_is_asked_once():
    w = [want("red", "goal_A")]
    r = run_case(BY["t01"], answers(form(w, []), form(w, [])))
    assert not r["ok"] and r["turns"] == 2 and len(r["objections"]) == 1 and "finished" not in r["wrong"]


def test_the_examples_in_the_prompt_fit_their_own_form():
    for line in SYSTEM.splitlines():
        if line.startswith('{"asked"'):
            a = json.loads(line)
            assert disagree(a["asked"], a["commands"], None, set()) == []


def test_what_cannot_be_done_needs_empty_commands_and_an_empty_form_does_not_end_the_order():
    assert disagree([want("orange", "goal_A")], [], None, set()) == []
    assert disagree([want("orange", "goal_A")], ["<ORIENT _ _ _>"], None, set())
    assert disagree([want("blue", "unknown")], list(bring("blue", goal("A"))), None, set())
    w = [want("red", "goal_A")]
    r = run_case(BY["t01"], answers(form(w, bring("red", goal("B"))), form([], []), form([], [])))
    assert len(r["objections"]) == 2 and r["turns"] == 3 and not r["ok"]


def test_the_third_check_set_is_also_there_in_english():
    assert [c.name for c in CASES if c.en] == [n for n in BY if n[0] == "x"]
    said = []

    def ask(talk):
        said.append(talk[1]["content"])
        return END
    run_case(BY["x04"], ask, english=True)
    assert said[0].startswith("Human: Take the yellow can")


def test_an_unknown_can_in_the_form_gets_a_plain_answer():
    assert "there is no orange can" in disagree([want("orange", "goal_A")], ["<GRAB <can orange _ _ _ _> _ _>"], None, set())[0]


# -- tidying up on the side of the LLM (wiki/20 13.38) ------------------------------------------------------------------
GO_A = f"<GO _ {goal('A')} _>"
RED, GREEN = bring("red", goal("A")), bring("green", goal("B"))
WANT = [dict(do="bring", can="red", place="goal_A", place_cans=[], not_touch="none")]


@pytest.mark.parametrize("cmds, held, left", [
    ((GO_A, *RED), None, RED),
    ((GO_A, *RED, GO_A, *GREEN), None, RED + GREEN),
    (("<ORIENT _ _ _>", GO_A, *RED), None, ("<ORIENT _ _ _>", *RED)),
    ((GO_A, *RED), "red", RED[1:]),                                                 # the whole list again with the can in the gripper
    (("<ORIENT _ _ _>", *RED), "red", ("<ORIENT _ _ _>", *RED[1:])),
    ((*RED, *GREEN), "red", RED[1:] + GREEN),
    ((*RED, *GREEN), "green", RED + GREEN),                                         # another can: not ours to repair
    ((GO_A, RED[0]), "red", RED[:1]),                                               # never empty, that would mean finished
    ((GO_A,), None, (GO_A,)),
    ((*RED, GO_A), None, (*RED, GO_A)),                                             # walks away at the end
    (RED, None, RED),
    ((), None, ()),
])
def test_what_is_too_much_falls_away(cmds, held, left):
    assert tidy(WANT, list(cmds), held) == list(left)


def test_a_can_already_brought_is_not_fetched_again_while_another_one_is_held():
    both, rest = [GO_A, *RED, *GREEN], list(GREEN[1:])
    assert tidy(WANT, both, "green", {"red"}) == rest and tidy(WANT, ["<ORIENT _ _ _>", *both], "green", {"red"}) == ["<ORIENT _ _ _>", *rest]
    assert tidy(WANT, both, "green", set()) == [*RED, *GREEN]                       # red still has to be fetched
    named = f"<TRANSPORT <can red _ _ _ _> {goal('A')} _>"
    assert tidy(WANT, [named, RED[2], *GREEN], "green", {"red"}) == rest
    assert tidy(WANT, [*GREEN[1:], *RED], "green", {"red"}) == [*GREEN[1:], *RED]
    unnamed = "<TRANSPORT _ " + goal("B") + " _>"
    assert tidy(WANT, [*RED, GREEN[0], unnamed], "green", {"red"}) == [unnamed] and tidy(WANT, [unnamed], "green") == [unnamed]
    assert tidy(WANT, both, None, {"red"}) == [*RED, *GREEN]


def test_a_go_the_human_wants_stays():
    go = dict(do="go", can="none", place="goal_A", place_cans=[], not_touch="none")
    assert tidy([go, *WANT], [GO_A, *RED], None) == [GO_A, *RED] and tidy([], [GO_A, *RED], None) == [GO_A, *RED]


def test_the_talk_says_what_was_carried_out():
    said = json.dumps(dict(asked=WANT, commands=[GO_A, *RED], say=""))
    r = run_case(BY["t01"], answers(said))
    assert r["ok"] and r["tidied"] == 1
    assert json.loads(next(m["content"] for m in r["talk"] if m["role"] == "assistant"))["commands"] == list(RED)
    assert any("All 3 commands are done" in m["content"] for m in r["talk"] if m["role"] == "user")


NO_GOAL = tuple(f"k{n:02d}" for n in range(1, 13))


def test_a_goal_nobody_named_is_asked_for():
    goals = [dict(WANT[0], can="red", place="goal_B")]
    first = json.dumps(dict(asked=goals, commands=list(bring("red", goal("B"))), say="I bring it to goal B"))
    for name in NO_GOAL:
        r = run_case(BY[name], answers(first))
        assert r["ok"] and r["sent"] == [] and r["turns"] == 1 and r["end"] == WHICH_GOAL and "which goal" in r["last_word"]
    for c in CASES:                                                                 # no order that names one is stopped
        for text in filter(None, (c.text, c.en)):
            named = any("<goal _ " in to for to in c.expect.values()) and any(to.startswith("<in_front_of near _ <goal") for to in c.expect.values())
            assert not (named and invented_goal(text, (), goals)), text
    for d in DIALOGS.values():
        past = []
        for c in d:
            assert not c.expect or not invented_goal(c.text, past, goals), c.text
            past.append(past_line(c.text, dict(end="finished"), "I have brought it."))
    assert not invented_goal("Red to the third goal.", (), [dict(WANT[0], place="table_middle")])


def test_after_the_question_for_the_goal_a_whole_order_is_wanted():
    first = json.dumps(dict(asked=[dict(WANT[0], can="red", place="goal_B")], commands=list(bring("red", goal("B"))), say=""))
    from bench.llm_dry import CANS, WHOLE, Session
    s = Session(DryRobot(dict(CANS)), answers(first))
    a, b = s.order("Take red to a goal."), s.order("The left one.")
    assert a["end"] == WHICH_GOAL and a["say"].startswith("You did not say which goal, A or B. I have done nothing.") and WHOLE in a["say"]
    assert b["end"] == "asked back" and b["say"] == a["say"]


def test_goals_that_do_not_exist():
    assert [c.name for c in CASES if no_such_goal(c.text) or no_such_goal(getattr(c, "en", "") or "")] == ["x16", "y15", "z15", "a16"]
    assert no_such_goal("Take it to the goal I mean, goal A or Tor B.") == []
    first = json.dumps(dict(asked=[dict(WANT[0], place="goal_B")], commands=[f"<GO _ {goal('B')} _>"], say="there is no goal D"))
    r = run_case(BY["y15"], answers(first))                                         # y: the objection made the LLM drive to goal B
    assert r["ok"] and r["turns"] == 2 and "no goal D" in r["objections"][0][0] and len(r["objections"][0]) == 1


# -- a can that must not be touched (wiki/20 13.40, 13.41) --------------------------------------------------------------
def sure(can="red", no="blue", place="goal_A"):
    return dict(do="bring", can=can, place=place, place_cans=[], not_touch=no)


def test_a_forgotten_avoid_is_filled_in():
    marked = list(bring("red", goal("A"), "<can blue _ _ _>"))
    assert add_avoid([sure()], list(RED), None) == marked and add_avoid([sure()], marked, None) == marked
    assert add_avoid([sure()], list(RED[1:]), "red") == marked[1:]                          # the can in the gripper is not named
    assert add_avoid([sure(no="none")], list(RED), None) == list(RED)
    assert add_avoid([sure(no="red")], list(RED), None) == list(RED)                        # nonsense: not ours to repair
    other = list(bring("red", goal("A"), "<can yellow _ _ _>"))
    assert add_avoid([sure()], other, None) == other and disagree([sure()], other, None, set())
    assert all(parse(t) for t in marked)


def test_a_can_that_is_not_there_is_not_avoided():
    for word in ("purple", "all", "others"):
        wrong = list(bring("red", goal("A"), f"<can {word} _ _ _>"))
        assert add_avoid([sure(no=word)], wrong, None) == list(RED)
    r = run_case(BY["t01"], answers(json.dumps(dict(asked=[sure(no="purple")], commands=wrong, say=""))))
    assert r["ok"] and r["filled"] == 1 and not r["objections"]


def test_no_answer_is_rejected_for_a_forgotten_avoid():
    r = run_case(BY["a01"], answers(json.dumps(dict(asked=[sure()], commands=list(RED), say=""))))
    assert r["ok"] and r["turns"] == 2 and r["filled"] == 1 and not r["objections"] and r["note"] == ""
    assert "<can blue _ _ _>" in r["talk"][1]["content"]                                    # the talk says what was sent


@pytest.mark.parametrize("text, wanted, left", [
    ("Bring green to goal A and avoid blue, red and yellow.", [sure("green")], ["red", "yellow"]),          # live run 4
    ("Bring blue to goal B and avoid red.", [sure("blue", "red", "goal_B")], []),
    ("Bring blue to goal B and avoid red.", [sure("blue", "none", "goal_B")], ["red"]),
    ("Red to goal A, don't touch any other can.", [sure()], ["green", "yellow"]),
    ("Red to goal A, don't touch the others.", [sure(no="others")], ["green", "blue", "yellow"]),
    ("Red to goal A. I am bored.", [sure(no="none")], []),
    ("Put yellow beside the red can.", [dict(sure("yellow", "none"), place="beside_can", place_cans=["red"])], []),
])
def test_what_the_form_has_no_place_for(text, wanted, left):
    assert not_spared(text, wanted) == left and bool(openly(text, wanted)) == bool(left)


def test_the_words_for_the_human():
    assert openly(BY["a08"].text, [sure("blue", "red")]) == "I can only be told to avoid one can, here red. I do not watch out for yellow."
    assert "You also named blue" in openly("Red to goal A and blue to goal B.", [sure(no="none")])       # an order that was forgotten
    assert openly("Red to goal A, avoid the purple can.", [sure(no="purple")]) == "There is no purple can on the table, so there is nothing to avoid."


def test_only_orders_with_several_cans_to_spare_get_a_note():
    for c in CASES:
        text = c.en or c.text
        if c.name[0] not in "xyza" or not c.good or c.held or not c.expect:
            continue
        w = [dict(do="bring", can=k, place="", not_touch=c.avoid or (c.spare or ("none",))[0], place_cans=[]) for k in c.expect]
        w[0]["place_cans"] = [x for x in ("red", "green", "blue", "yellow") if f"<can {x}" in " ".join(c.expect.values())]
        assert not_spared(text, w) == [x for x in ("red", "green", "blue", "yellow") if x in c.spare[1:]], c.name


def test_one_of_several_cans_has_to_be_named():
    c = BY["a08"]
    assert not misunderstood(c, list(c.good[0])) and not misunderstood(c, list(bring("blue", goal("A"), "<can yellow _ _ _>")))
    assert misunderstood(c, list(bring("blue", goal("A")))) == ["none of red, yellow named as avoid"]
    assert not misunderstood(BY["a12"], list(RED))                                          # "any other can": no colour to name


def test_the_human_is_told_before_the_robot_starts():
    from bench.llm_dry import converse
    did = []

    class Seen(DryRobot):
        def command(self, texts):
            did.append("start")
            super().command(texts)
    c = BY["a08"]
    said = json.dumps(dict(asked=[sure("blue", "red")], commands=list(c.good[0]), say=""))
    r = converse(Seen({"red": (0.3, 0.15), "blue": (0.35, -0.2)}), c.text, answers(said), did.append)
    assert len(did) == 2 and "yellow" in did[0] and did[1] == "start" and r["not_spared"] == ["yellow"] and r["note"] == did[0]


def test_one_can_to_spare_holds_for_the_whole_order():
    red, green = list(bring("red", goal("A"), "<can blue _ _ _>")), list(bring("green", goal("B"), "<can blue _ _ _>"))
    for first, second in (("blue", "none"), ("none", "blue"), ("blue", "blue")):
        form = [sure(no=first), sure("green", second, "goal_B")]
        assert add_avoid(form, [*RED, *GREEN], None) == [*red, *green]
        assert disagree(one_known(form), [*red, *green], None, set()) == []


def test_it_does_not_hold_for_every_can_if_it_is_moved_itself_or_there_are_two():
    moved = [sure(no="green"), sure("green", "none", "goal_B")]                             # red without touching green, then green
    assert add_avoid(moved, [*RED, *GREEN], None) == [*bring("red", goal("A"), "<can green _ _ _>"), *GREEN]
    two = [sure(no="blue"), sure("green", "yellow", "goal_B"), sure("yellow", "none", "goal_A")]
    assert [w["not_touch"] for w in one_known(two)] == ["blue", "yellow", "none"]
    beside = [sure(no="blue"), dict(sure("green", "none"), place="beside_can", place_cans=["blue"])]
    assert [w["not_touch"] for w in one_known(beside)] == ["blue", "none"]


def test_the_can_just_brought_is_not_to_be_avoided_if_the_form_names_none():
    form = [sure(no="green"), sure("green", "none", "goal_B")]                              # b07: the commands avoided red on the second trip
    wrong = [*bring("red", goal("A"), "<can green _ _ _>"), *bring("green", goal("B"), "<can red _ _ _>")]
    r = run_case(BY["b07"], answers(json.dumps(dict(asked=form, commands=wrong, say=""))))
    assert r["ok"] and not r["objections"]
    blue = list(bring("green", goal("B"), "<can blue _ _ _>"))                              # blue was not brought: maybe the form forgot it
    assert add_avoid(form[1:], blue, None) == blue and disagree(form[1:], blue, None, set())
    assert add_avoid(form[1:], blue, None, {"blue"}) == list(GREEN)                         # brought with an earlier answer


def test_an_entry_that_is_no_order_does_not_hide_a_can():
    form = [sure("green", "none", "goal_B"), dict(sure("red", "none", "unknown"), do="go")]      # b03: "leave red where it is"
    assert not_spared("Bring green to goal B and leave red where it is.", form) == ["red"]
    assert "do not avoid it" in openly("Bring green to goal B and leave red where it is.", form)


def test_the_misunderstood_order_of_the_fifth_check_set_is_right_now():
    c = BY["a07"]
    form = [sure("red", "none", "goal_B"), sure("yellow", "green", "goal_A")]
    cmds = [*bring("red", goal("B")), *bring("yellow", goal("A"), "<can green _ _ _>")]
    r = run_case(c, answers(json.dumps(dict(asked=form, commands=cmds, say=""))))
    assert r["ok"] and r["filled"] == 1 and not r["objections"]


def test_the_last_word_about_avoiding_is_always_true():
    marked = bring("red", goal("A"), "<can blue _ _ _>")
    assert cannot_tell(list(marked)) == "I tried to avoid the blue can, but I cannot tell whether I touched it."
    assert cannot_tell([*RED, *GREEN]) == "" == cannot_tell([])
    beside = "<TRANSPORT _ <between _ _ <can red _ _ _ _> <can blue _ _ _>> _>"
    assert cannot_tell([beside]) == ""                                                      # a can of the target is not avoided
    assert "the blue and the green can" in cannot_tell([*marked, *bring("yellow", goal("A"), "<can green _ _ _>")])


# -- looking for cans and asking the robot (concept 9.5, wiki/20 13.46) ---------------------------------------------------
def find(can="red"):
    return dict(do="find", can=can, place="none", place_cans=[], not_touch="none")


def look(can="red"):
    return f"<SEARCH <can {can} _ _ _ _> _ _>"


def said(asked, *commands):
    return json.dumps(dict(asked=asked, commands=list(commands), say="It is at goal A."))


def test_the_human_hears_the_robot_and_not_the_llm():
    r = run_case(BY["f01"], answers(said([find()], look()), said([])))
    assert r["ok"] and r["last_word"] == "I have seen the red can in the half of the table in front of goal B."
    r = run_case(BY["f04"], answers(said([find("yellow")], look("yellow")), said([])))
    assert r["ok"] and r["last_word"] == "I did not find the yellow can." and "do not search again" in str(r["talk"])
    r = run_case(BY["f03"], answers(said([find("all")], look("_")), said([])))
    assert r["ok"] and r["last_word"].count("I have seen") == 4


def test_a_question_moves_nothing_and_the_answer_goes_to_the_llm():
    r = run_case(BY["f06"], answers(said([find("all")], "<SEEN <can ? _ _ _ _> ?>"), said([])))
    assert r["ok"] and r["last_word"].count("I have seen") == 2 and '"answers"' in str(r["talk"]) and "only what is in the picture" in r["last_word"]
    r = run_case(BY["f03"], answers(said([find("all")], "<IS <can ? _ _ _ _> ?>"), said([find("all")], look("_")), said([])))
    assert r["ok"]                                                                          # nothing on the map yet: it has to look


def test_finding_without_looking_is_objected_to():
    assert disagree([find()], [], None, set()) and not disagree([find()], [], None, set(), {"red"}) and not disagree([find()], [], None, set(), {"all"})
    assert disagree([find("all")], [look()], None, set()) and not disagree([find("all")], [look("_")], None, set())
    assert "no silver can" in disagree([find("silver")], [look("silver")], None, set())[0]
    assert "nothing true" in run_case(BY["f01"], answers(said([find()]), said([find()])))["wrong"][0]


def test_bringing_and_finding_in_one_order():
    form = [sure("green", "none", "goal_B"), find()]
    r = run_case(BY["c17"], answers(said(form, *bring("green", goal("B")), look()), said([])))
    assert r["ok"] and r["last_word"].startswith("I have brought the green can to goal B. I have seen the red can")
    assert not run_case(BY["c17"], answers(said(form, *bring("green", goal("B"))), said([])))["ok"]


@pytest.mark.parametrize("text, words", [
    ("<IS <can blue _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>", "On my map the blue can is at goal A."),
    ("<DONE _ <SEEN <can red _ _ _ _> <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ B _ _>>> _>>>", "I have seen the red can in the corner left of goal B."),
    ("<SEEN <can red _ _ _ _> <behind near _ <can green _ _ _ _> _>>", "I have seen the red can close to the green can, behind it as I see it."),
    ("<IS <can red _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>", "On my map the red can is in my gripper."),
    ("<FAILED pose_unknown <IS <can red _ _ _ _> _>>", "I do not know where I am, so I cannot say where the red can is."),
    ("<FAILED not_found <IS <can _ _ _ _ _> _>>", "I did not find a can."), ("<FACES <me _ _ _ _ _> <at _ _ <goal _ B _ _ _> _>>", "")])
def test_plain_words(text, words):
    assert in_words(text) == words


def test_what_do_you_see_names_no_can_and_an_old_place_is_not_told():
    r = run_case(BY["f06"], answers(said([find("none")], "<SEEN <can ? _ _ _ _> ?>"), said([])))
    assert r["ok"] and not r["objections"]
    blue = sure("blue", "none")
    r = run_case(BY["f05"], answers(said([find("blue")], look("blue")), said([blue], *bring("blue", goal("A"))), said([])))
    assert r["ok"] and "I have seen" not in r["last_word"]
    r = run_case(BY["f05"], answers(said([blue], look("blue"), *bring("blue", goal("A"))), said([])))
    assert r["ok"] and "I have seen" not in r["last_word"]
    r = run_case(BY["f05"], answers(said([blue, find("blue")], *bring("blue", goal("A")), look("blue")), said([])))
    assert r["ok"] and "I have seen the blue can at goal A" in r["last_word"]


def test_what_the_llm_cannot_know_is_not_told():
    """Live 2027-01-01: "no can was touched", "all other cans are in their original positions"."""
    from bench.llm_dry import delivered
    told = [json.dumps(dict(asked=[sure("red", "blue")], commands=list(bring("red", goal("A"), "<can blue _ _ _>")), say="")),
            json.dumps(dict(asked=[], commands=[], say="The red can is at goal A, and no can was touched."))]
    r = run_case(CASES[0], lambda talk: told.pop(0))
    assert r["last_word"].startswith("I have brought the red can to goal A. I tried to avoid the blue can, but") and "no can" not in r["last_word"]
    for to, words in ((goal("B"), "to goal B"), ("<left_of near _ <can green _ _ _ _> _>", "next to the green can"),
                      ("<in _ _ <corner _ _ _ _ <left_of _ _ <goal _ B _ _>>> _>", "into the corner left of goal B"),
                      ("<between _ _ <can green _ _ _ _> <can blue _ _ _>>", "to its place")):
        assert delivered(dict(sent=list(bring("red", to)), brought=["red"])) == f"I have brought the red can {words}."
    again = [*bring("red", goal("A")), *bring("blue", goal("A")), *bring("red", goal("B"))]
    assert delivered(dict(sent=again, brought=["blue", "red"])) == "I have brought the blue can to goal A. I have brought the red can to goal B."
    assert delivered(dict(sent=["<RELEASE _ _ _>"], brought=[])) == "" and delivered(dict(sent=["<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>"], brought=["red"])).endswith("to goal A.")
    assert "red can to its place" in delivered(dict(sent=[], brought=["red"]))


def test_what_do_you_see_also_tells_what_is_only_on_the_map():
    """Live 2027-01-01: yellow was on the map from the turn before, and the answer named three cans."""
    from bench.llm_dry import CANS

    class Blink(DryRobot):
        def command(self, texts):
            super().command(texts)
            self.log = [t for t in self.log if "<can yellow " not in t]
    c = BY["f03"]
    plain = run_case(c, answers(said([find("all")], look("_")), said([])))["last_word"]
    r = run_case(c, answers(said([find("all")], look("_")), said([])), robot=Blink(CANS, fresh=True))
    assert plain.count("I have seen") == 4 and "On my map" not in plain
    assert r["last_word"].count("I have seen") == 3 and "On my map the yellow can is " in r["last_word"]


def test_the_same_search_is_not_driven_twice():
    r = run_case(BY["f03"], answers(*[said([find("all")], look("_"))] * 3))
    assert r["ok"] and r["turns"] == 2 and r["last_word"].count("I have seen") == 4 and str(r["talk"]).count("All 1 commands are done") == 1
    r = run_case(BY["f05"], answers(said([find("blue")], look("blue")), said([sure("blue", "none")], look("blue"), *bring("blue", goal("A"))), said([])))
    assert r["ok"]                                                                          # more than the search: carried out


@pytest.mark.parametrize("text, note", [
    ("Bring green to goal B and leave red where it is.", True), ("Green to goal B, red must stay put.", True), ("Green to goal B but do not move red.", True),
    ("Get the green can and leave it at goal B.", False), ("Move green to goal B.", False), ("Put the green can at goal B, then find red.", False)])
def test_a_wish_to_spare_a_can_that_was_not_understood_is_told(text, note):
    form = [sure("green", "none", "goal_B"), find()]
    assert ("not understood any can as one to avoid" in openly(text, form)) == note
    assert "not understood" not in openly(text, [sure("green", "red", "goal_B")])


# -- sessions (wiki/20 13.47) ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", DIALOGS)
def test_every_session_can_be_solved(name):
    left = [t for c in DIALOGS[name] for t in (*[json.dumps({"commands": list(g), "say": ""}) for g in c.good], END)]
    out = run_dialog(DIALOGS[name], lambda talk: left.pop(0))
    assert all(r["ok"] for r in out), [(r["case"], r["wrong"]) for r in out]


def test_doing_an_old_order_again_is_seen():
    blue = json.dumps({"commands": list(bring("blue", goal("B"))), "say": ""})
    both = json.dumps({"commands": [*bring("blue", goal("A")), *bring("green", goal("A"), "<can blue _ _ _>")], "say": ""})
    left = [blue, END, both, END]
    a, b = run_dialog(DIALOGS["g2"], lambda talk: left.pop(0))
    assert a["ok"] and "blue was moved" in b["wrong"]


def test_the_past_is_short_and_a_single_order_looks_as_before():
    talks, ask = [], lambda talk: (talks.append(talk[1]["content"]), END)[1]
    converse(DryRobot({"red": (0.3, 0.1)}), "Hello.", ask)
    converse(DryRobot({"red": (0.3, 0.1)}), "Hello.", ask, past=[f"- order {n} -> done" for n in range(9)])
    assert talks[0].startswith("Human: Hello.") and talks[1].endswith(talks[0])
    assert talks[1].count("-> done") == PAST_MAX and "order 8 " in talks[1] and "order 0 " not in talks[1]


def test_nothing_to_avoid_is_no_wish_to_spare_a_can():
    form = [sure("yellow", "none", "goal_B")]
    assert openly("Now yellow to goal B, nothing to avoid this time.", form) == ""
    assert "not understood any can" in openly("Yellow to goal B, and avoid the one at the rail.", form)


@pytest.mark.parametrize("change, told", [
    ({}, ""),
    (dict(brought=[], trouble={"red": "lost"}), "I have not brought the red can: it slipped out of my gripper."),
    (dict(asked=[sure("red", "none"), sure("blue", "none")], trouble={"blue": "not_found"}), "I have brought the red can. I have not brought the blue can: I did not find it."),
    (dict(asked=[], last_failed="unreachable", held="red"), "I have not finished: I did not get there. The red can is still in my gripper."),
    (dict(end="stuck"), "I stopped before the order was finished (stuck)."),
    (dict(sent=[], brought=[]), ""),                        # impossible, the LLM says why
    (dict(sent=[], brought=[], end="stuck"), "I have done nothing: I could not make commands of this order that the robot can carry out."),
])
def test_the_program_tells_what_did_not_work_out(change, told):
    from bench.llm_dry import last_word, not_done
    done = "I have brought the red can to goal A."
    r = dict(end="finished", sent=list(bring("red", goal("A"))), asked=[sure("red", "none")], brought=["red"], trouble={}, last_failed=None, held=None,
             found=[], note="", now=False)
    r.update(change)
    assert not_done(r) == told and last_word(r, "Everything is done.") == (told or (done if r["brought"] else "Everything is done."))


def test_asking_for_a_can_that_is_in_the_gripper():
    r = DryRobot({"blue": (0.3, 0.1), "red": (-0.3, 0.1)}, held="blue")
    left = [said([find("blue")], look("blue")), END]
    c = converse(r, "Where is the blue can?", lambda talk: left.pop(0))
    from bench.llm_dry import last_word, no_search
    assert c["end"] == "finished" and c["sent"] == [] and r.w.carried == 2
    assert "in my gripper" in last_word(c, "x") and "did not find" not in last_word(c, "x")
    after = ["<RELEASE _ _ _>", look("_")]
    assert no_search(after, "blue") == after and no_search([look("_")], "blue") == ["<IS <can ? _ _ _ _> ?>"] and no_search([look("_")], None) == [look("_")]


def test_with_a_can_in_the_gripper_nobody_is_told_to_turn_round():
    from bench.llm_dry import NEXT
    s = dict(reports=[], failed="not_found", held="blue", cans=[], done=0)
    go = [bring("blue", goal("B"))[1]]
    assert NEXT["lost_with_can"] in in_short(go, s) and NEXT["lost"] in in_short(go, dict(s, held=None)) and NEXT["nothing_known"] in in_short([bring("blue", goal("B"))[0]], dict(s, held=None))


def test_looking_first_and_bringing_then_is_fine():
    left = [said([sure("red", "none")], look("red")), said([sure("red", "none")], *bring("red", goal("A"))), END]
    c = converse(DryRobot({"red": (0.3, 0.1)}, fresh=True), "Bring red to goal A.", lambda talk: left.pop(0))
    assert c["end"] == "finished" and c["objections"] == [] and c["brought"] == ["red"]
    left = [said([sure("red", "none")], look("red"))] * 3                       # only looking is not bringing
    c = converse(DryRobot({"red": (0.3, 0.1)}, fresh=True), "Bring red to goal A.", lambda talk: left.pop(0))
    assert c["end"] == "stuck" and c["objections"] and c["brought"] == []


def test_after_the_release_nothing_is_carried_any_more():
    case = Case("x", "", (), {"green": goal("A")}, held="yellow")
    green = bring("green", goal("A"))
    assert misunderstood(case, ["<RELEASE _ _ _>", green[1], *green]) == []
    assert misunderstood(case, [bring("yellow", goal("A"))[1], "<RELEASE _ _ _>", *green]) == ["yellow brought away unasked"]


@pytest.mark.parametrize("whole, text", [(w, t) for w, texts in (
    (True, ("Bring red to goal A.", "Forget it. Bring blue to goal A.", "Put it down and bring green to goal A instead.", "Where is the yellow can?", "Look for blue again.",
            "Bring die rote Dose zu Tor A.", "Wo ist Gelb?", "Turn around.", "Drive to goal B.", "Put green next to the red can.", "Search for all cans.",
            "Yellow to A and red to B without bumping green.", "Locate green.", "What do you see right now?", "Stell Rot in die Tischmitte.", "Bring die lila Dose zu Tor B.")),
    (False, ("Try again.", "Go on.", "Bring it to goal B.", "Then take the green one instead.", "Okay, bring yellow there instead.", "And the missing one?", "Now do the rest.",
             "Do that once more.", "What went wrong?", "Did that work?", "Can you see it now?", "Please repeat the part that did not work.", "Nochmal.", "Bring sie zu Tor B.",
             "Try the one that failed again.", "Once more the can you did not find.", "Why is it not there?", "One more time, please.", "What was the problem?")))
    for t in texts])
def test_whole_orders_and_orders_that_need_the_one_before(whole, text):
    from bench.llm_dry import whole_order
    assert whole_order(text) == whole


def test_after_a_failure_the_program_asks_for_a_whole_order_without_the_llm():
    from bench.llm_dry import WHOLE, Session
    r, left, talks = DryRobot({"blue": (0.3, 0.1)}, fresh=True), [said([sure("red", "none")], *bring("red", goal("A"))), *[said([sure("red", "none")])] * 2], []

    def ask(talk):
        talks.append(talk)
        return left.pop(0)
    s = Session(r, ask)
    a = s.order("Bring red to goal A.")
    assert a["say"] == f"I have not brought the red can: I did not find it. {WHOLE}"
    n = len(talks)
    for vague in ("Try again.", "What went wrong?"):
        b = s.order(vague)
        assert b["end"] == "asked back" and b["say"] == a["say"] and b["sent"] == [] and len(talks) == n
    left += [said([sure("blue", "none")], *bring("blue", goal("A"))), END, said([sure("blue", "none", "goal_B")], *bring("blue", goal("B"))), END]
    c = s.order("Bring blue to goal A.")
    assert c["end"] == "finished" and WHOLE not in c["say"] and "Earlier" not in str(talks[n][1])
    s.order("Now to the other goal.")                       # it worked: the session goes on as before
    assert "- Bring blue to goal A. -> " in str(talks[n + 2][1]) and "red" not in talks[n + 2][1]["content"].split("The new order")[0]


@pytest.mark.parametrize("text, first", [("Bring red to goal A.", True), ("Bring blue to goal B.", False), ("Set blue down and bring red to goal A.", True)])
def test_another_can_in_the_gripper_is_set_down_by_the_program(text, first):
    from bench.llm_dry import Session
    r, sent = DryRobot({"blue": (0.3, 0.1), "red": (-0.2, 0.2)}, held="blue"), []
    old = r.command
    r.command = lambda texts: (sent.append(texts), old(texts))
    s = Session(r, lambda talk: json.dumps({"commands": [], "say": "x"}))
    s.bad = "I have not brought the blue can: I did not get there. The blue can is still in my gripper."
    s.order(text)
    assert sent == ([["<RELEASE _ _ _>"]] if first else [])


def test_not_seen_but_on_the_map():
    from bench.llm_dry import last_word
    r, left = DryRobot({"red": (0.3, 0.1)}), [said([find("red")], look("red")), END]

    def blind(texts):                                       # the robot looks round and misses the can it has on its map
        r.log, r.failed = ["<FAILED not_found _>"], "not_found"
    r.command = blind
    w = last_word(converse(r, "Where is the red can?", lambda talk: left.pop(0)), "x")
    assert w.startswith("I did not find the red can. On my map the red can is ")
    r.w.cans, left = {}, [said([find("red")], look("red")), END]
    assert last_word(converse(r, "Where is the red can?", lambda talk: left.pop(0)), "x") == "I did not find the red can."


@pytest.mark.parametrize("times, end", [(2, "finished"), (5, "stuck")])
def test_the_same_failure_again_and_again_ends_the_order(times, end):
    r, go = DryRobot({"red": (0.3, 0.1)}, faults=[("TRANSPORT", "unreachable")] * times), list(bring("red", goal("A")))
    form, n = [sure("red", "none")], []

    def ask(talk):
        n.append(1)
        last = talk[-1]["content"]
        return said(form, *(go if len(n) == 1 else go[1:] if "FAILED" in last else ()))
    c = converse(r, "Bring red to goal A.", ask)
    assert c["end"] == end and len(n) == (4 if end == "finished" else 3)
    assert c["trouble"] == ({} if end == "finished" else {"red": "unreachable"})


def test_a_go_to_look_from_there_stays_after_not_found():
    from bench.llm_dry import NEXT
    go = "<GO _ <beside near _ <can green _ _ _ _> _> _>"
    assert tidy(WANT, [go, *RED], None) == list(RED) and tidy(WANT, [go, *RED], None, look=True) == [go, *RED]
    assert tidy(WANT, [*RED, go, *GREEN], None, look=True) == [*RED, *GREEN]
    s = dict(reports=[], failed="not_found", held=None, cans=["<IS <can green _ _ _ _> <in _ _ <field _ _ middle _ _> _>>"], done=0)
    assert NEXT["not_found"] in in_short(list(RED), s) and NEXT["nothing_known"] in in_short(list(RED), dict(s, cans="not seen yet"))
    assert NEXT["nothing_known"] in in_short(list(RED), dict(s, cans=[s["cans"][0].replace("green", "red")]))       # only the can itself, hidden
