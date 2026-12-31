"""Robot language (robot/language): grammar, resolver, checker, reports. Pure geometry, no simulation."""
import math
import random
from types import SimpleNamespace

import pytest

from robot.language.describe import answer, receive, statement, success_statement
from robot.language.geometry import CAN_R, PLACES, MeaningError, body_thing, can_thing
from robot.language.grammar import BLOCKS, MEASURE, GrammarError, fill, kind_of, parse, render, slots
from robot.language.resolver import RELEASE_BACK_M, RELEASE_MIN_M, Refusal, check, find, resolve
from robot.language.vectors import Codebook
from robot.language.world import WorldState, world_from_e3a

R, G, B, Y = 0, 1, 2, 3
GOAL_A = "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>"
GOAL_B = "<TRANSPORT _ <in_front_of near _ <goal _ B _ _ _> _> _>"

VALID = {
    "table": [
        "<GRAB <can _ _ _ _ <left_of near _ <can red _ _ _>>> _ _>",
        "<GRAB <can red _ _ _ _> _ _>", GOAL_A, "<RELEASE _ _ _>",
        "<TRANSPORT <can red _ _ _ _> <at contact _ <rail _ long middle _ <right_of _ _ <goal _ B _ _>>> _> _>",
        "<TRANSPORT <can blue _ _ _ _> <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ A _ _>>> _> _>",
        "<GO _ <between _ _ <can green _ _ _ _> <can red _ _ _>> <can blue _ _ _>>",
        "<GO _ <in_front_of 30cm _ <you _ _ _ _ _> _> _>",
        "<GO <gripper _ _ _ _ _> <in_front_of 5cm _ <can blue _ _ _ _> _> _>",
        "<LOOK _ <at _ _ <goal _ B _ _ _> _> _>",
        "<FACE _ <at _ _ <rail _ short middle _ <left_of _ _ <goal _ A _ _>>> _> _>",
        "<STOP _ _ _>",
        "<IS <nothing _ _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>",
        "<IS <me _ _ _ _ _> ?>", "<IS <can ? _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>",
        "<IS ? <in _ _ <gripper _ _ _ _ _> _>>",
        "<LOOKS <me _ _ _ _ _> <at _ _ <goal _ B _ _ _> _>>",
        "<FAILED lost <IS <can red _ _ _ _> <behind near _ <me _ _ _ _ _> _>>>",
        "<FAILED ambiguous _>",
    ],
    "room": ["<GO _ <in_front_of near _ <door _ open _ _ <behind _ _ <table _ _ _ _>>> _> _>"],
    "workbench": ["<GRAB <hammer _ _ handle _ <beside _ _ <box red _ _ _>>> _ _>"],
}
INVALID = [
    "<GRAB _ _ _>", "<GRAB <can red> _ _>", "<GRAB <can long _ _ _ _> _ _>",
    "<GO _ <between _ _ <can red _ _ _ _> _> _>",
    "<GO <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _> _>",
    "<GRAB <can ? _ _ _ _> _ _>", "<GRAB <nothing _ _ _ _ _> _ _>",
    "<GRAB <can _ _ _ _ <left_of near _ _>> _ _>", "<STOP _ _ _> <", "", "<JUMP _ _ _>",
    "<TRANSPORT _ <in_front_of far _ <goal _ A _ _ _> _> _>",          # far is no word (user 2026-12-22)
]


def world(pose=(0.0, 0.0, 0.0), carried=None, **cans):
    idx = {"red": R, "green": G, "blue": B, "yellow": Y}
    return WorldState(pose, {idx[c]: xy for c, xy in cans.items()}, {k: 0.01 for k in range(4)}, carried)


def carrying(can, xy, yaw=0.0, **cans):
    """World in which the gripper holds `can` at xy."""
    w = world((xy[0] - 0.135 * math.cos(yaw), xy[1] - 0.135 * math.sin(yaw), yaw), can, **cans)
    w.cans[can] = xy
    return w


# -- grammar -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile,text", [(p, t) for p, ts in VALID.items() for t in ts])
def test_valid_sentences_round_trip(profile, text):
    v = parse(text, profile)
    assert len(v) == {"action": 40, "predicate": 35, "status": 37}[kind_of(v)]
    assert render(v) == text
    m = Codebook(profile).encode(v)
    back = Codebook(profile).decode(m, BLOCKS[kind_of(v)])
    assert all(back[p] == w or MEASURE.fullmatch(w) for p, w in v.items())


@pytest.mark.parametrize("text", INVALID)
def test_invalid_sentences_are_rejected(text):
    with pytest.raises(GrammarError):
        parse(text)


def test_you_me_and_pusher_are_synonyms():
    a, b = (parse(f"<GO _ <in_front_of 30cm _ <{w} _ _ _ _ _> _> _>") for w in ("you", "me"))
    assert a == b
    assert parse("<IS _ <in _ _ <pusher _ _ _ _ _> _>>")["target.anchor.class"] == "gripper"


def test_new_word_keeps_input_size_and_old_vectors():
    cb = Codebook()
    old = parse(GOAL_A)
    before = cb.encode(old)
    cb.add("color", "orange")
    new = parse("<GRAB <can orange _ _ _ _> _ _>", vocabulary=cb.vocabulary())
    assert cb.encode(old) == before and len(cb.encode(new)) == 40 and cb.decode(cb.encode(new)) == new


# -- which thing is meant ----------------------------------------------------------------------------------------------
def test_long_rail_left_of_a_is_the_one_right_of_b():
    def rail(side, goal):
        v = fill("predicate", object__class="rail", object__mark="long", object__place__relation=side,
                 object__place__anchor__class="goal", object__place__anchor__mark=goal)
        return find(v, "object.", world())
    assert rail("left_of", "A") == rail("right_of", "B")
    assert rail("left_of", "A").xy == (0.0, -0.40)
    assert rail("right_of", "A") == rail("left_of", "B") != rail("left_of", "A")


def test_corner_left_of_goal_a_and_half_in_front_of_b():
    o = resolve("<TRANSPORT _ <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ A _ _>>> _> _>",
                carrying(R, (0.0, 0.0), math.pi), "llm")
    assert o.target_xy == pytest.approx((-0.75 + CAN_R, -0.40 + CAN_R))
    v = fill("predicate", object__class="half", object__place__relation="in_front_of",
             object__place__anchor__class="goal", object__place__anchor__mark="B")
    assert find(v, "object.", world()).xy == (0.375, 0.0)


def test_several_matches_ask_back_with_one_report_per_candidate():
    w = world(red=(0.3, 0.1), green=(-0.3, 0.1))
    order, reports = receive("<GRAB <can _ _ _ _ _> _ _>", w, "llm")
    assert order is None and len(reports) == 2
    assert all(r.startswith("<FAILED ambiguous <IS <can ") for r in reports)
    assert {parse(r)["statement.object.color"] for r in reports} == {"red", "green"}
    assert resolve("<GRAB <can _ _ _ nearest _> _ _>", world((0.1, 0.1, 0.0), red=(0.3, 0.1), green=(-0.3, 0.1)),
                   "llm").can == R


def test_left_of_a_can_means_near_it_unless_a_distance_is_given():
    w = world(red=(0.3, 0.0), blue=(0.3, 0.17), green=(-0.3, 0.3))         # both on the left side, only blue is near
    assert resolve("<GRAB <can _ _ _ _ <left_of _ _ <can red _ _ _>>> _ _>", w, "llm").can == B
    assert resolve("<GRAB <can _ _ _ _ <left_of 60cm _ <can red _ _ _>>> _ _>", w, "llm").can == G
    del w.cans[B]
    with pytest.raises(Refusal, match="not_found"):
        resolve("<GRAB <can _ _ _ _ <left_of _ _ <can red _ _ _>>> _ _>", w, "llm")


def test_corner_without_place_asks_back():
    order, reports = receive("<TRANSPORT _ <in _ _ <corner _ _ _ _ _> _> _>", carrying(R, (0.0, 0.0)), "llm")
    assert order is None and len(set(reports)) == 4


def test_borderline_match_asks_instead_of_guessing():
    cmd = "<GRAB <can _ _ _ _ <left_of _ map <can red _ _ _>>> _ _>"      # map view: left = -Y
    w = world(red=(0.3, 0.0), blue=(0.4, 0.02))
    w.can_sigma = {k: 0.05 for k in range(4)}
    with pytest.raises(Refusal, match="ambiguous"):
        resolve(cmd, w, "llm")
    w.cans[B] = (0.4, -0.2)
    assert resolve(cmd, w, "llm").can == B


def test_left_is_seen_from_the_robot_and_frozen_on_arrival():
    w = carrying(B, (0.0, 0.0), red=(0.4, 0.0))
    o = resolve("<TRANSPORT _ <left_of near _ <can red _ _ _ _> _> _>", w, "llm")
    assert o.target_xy == pytest.approx((0.4, 0.1 + 2 * CAN_R))
    there = carrying(B, o.target_xy, -math.pi / 2, red=(0.4, 0.0))          # now facing the red can from the side
    assert check(o, there).done


# -- goals -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gap_cm,done", [(1, True), (5, True), (9.5, True), (10.5, False), (25, False)])
def test_goal_is_reached_up_to_10_cm(gap_cm, done):
    o = resolve(GOAL_B, carrying(R, (0.0, 0.0)), "llm")
    assert o.target_xy == pytest.approx((0.75 - CAN_R - 0.05, 0.0)) and o.tol_m == pytest.approx(0.05)
    assert check(o, carrying(R, (0.75 - CAN_R - gap_cm / 100, 0.0))).done is done


def test_beside_the_goal_board_does_not_count():
    o = resolve(GOAL_B, carrying(R, (0.0, 0.0)), "llm")
    assert not check(o, carrying(R, (0.66, 0.15))).done


def test_check_is_uncertain_near_the_border_and_needs_the_can():
    o = resolve(GOAL_B, carrying(R, (0.0, 0.0)), "llm")
    v = check(o, carrying(R, (0.75 - CAN_R - 0.09, 0.0)))
    assert v.done and not v.certain
    lost = carrying(R, o.target_xy)
    lost.carried = None
    assert not check(o, lost).done


def test_three_cans_fit_in_front_of_one_goal():
    placed = {}
    for k, name in ((R, "red"), (G, "green"), (Y, "yellow")):
        o = resolve(GOAL_B, carrying(k, (0.0, 0.0), **placed), "llm")
        assert all(math.dist(o.target_xy, p) >= 2 * CAN_R for p in placed.values())
        placed[name] = o.target_xy
    with pytest.raises(Refusal, match="unreachable"):
        resolve(GOAL_B, carrying(B, (0.0, 0.0), **placed), "llm")


def test_named_part_that_is_occupied_is_unreachable():
    cmd = "<TRANSPORT _ <at contact _ <rail _ long middle _ <left_of _ _ <goal _ A _ _>>> _> _>"
    assert resolve(cmd, carrying(R, (0.2, 0.0)), "llm").target_xy == pytest.approx((0.0, -0.40 + CAN_R))
    with pytest.raises(Refusal, match="unreachable"):
        resolve(cmd, carrying(R, (0.2, 0.0), blue=(0.0, -0.36)), "llm")


def test_goal_has_no_inside():
    with pytest.raises(MeaningError, match="in_front_of near"):
        resolve("<TRANSPORT _ <in _ _ <goal _ A _ _ _> _> _>", carrying(R, (0.0, 0.0)), "llm")


# -- preconditions, origin, hint ---------------------------------------------------------------------------------------
def test_preconditions():
    free, full = world(red=(0.3, 0.0), blue=(0.0, 0.3)), carrying(R, (0.0, 0.0), blue=(0.0, 0.3))
    for cmd, w in (("<GRAB <can blue _ _ _ _> _ _>", full), (GOAL_A, free), ("<RELEASE _ _ _>", free),
                   ("<TRANSPORT <can blue _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _> _>", full),
                   ("<GO _ <at near _ <can blue _ _ _ _> _> _>", full)):
        with pytest.raises(Refusal, match="precondition"):
            resolve(cmd, w, "llm")
    with pytest.raises(Refusal, match="not_found"):
        resolve("<GRAB <can green _ _ _ _> _ _>", free, "llm")


def test_release_needs_room_behind():
    assert resolve("<RELEASE _ _ _>", carrying(R, (0.0, 0.0)), "llm").can == R
    with pytest.raises(Refusal, match="unreachable"):
        resolve("<RELEASE _ _ _>", carrying(R, (-0.5, 0.0)), "llm")
    with pytest.raises(Refusal, match="unreachable"):
        resolve("<RELEASE _ _ _>", carrying(R, (0.2, 0.0), blue=(-0.05, 0.0)), "llm")
    # 3 cm short on a map that is off by more than that: not sure enough to stand there with the can for good
    assert resolve("<RELEASE _ _ _>", carrying(R, (0.2, 0.0), blue=(-0.15, 0.0)), "llm").can == R


def test_release_walks_back_as_far_as_there_is_room():
    full = resolve("<RELEASE _ _ _>", carrying(R, (0.0, 0.0)), "llm").room_m
    assert full == RELEASE_BACK_M
    rooms = [resolve("<RELEASE _ _ _>", carrying(R, (x, 0.0)), "llm").room_m for x in (-0.36, -0.39, -0.42)]
    assert rooms == sorted(rooms, reverse=True) and rooms[0] > rooms[-1] >= RELEASE_MIN_M       # the rail comes closer
    w = carrying(R, (0.0, 0.0))
    w.pose = (0.68, 0.0, 0.0)                               # pushed off the table on its map, at goal B: the way back leads onto it
    assert resolve("<RELEASE _ _ _>", w, "llm").room_m == RELEASE_BACK_M


SMALL = ["<GO _ <in_front_of 30cm _ <you _ _ _ _ _> _> _>", "<FACE _ <at _ _ <goal _ A _ _ _> _> _>",
         "<LOOK _ <at _ _ <goal _ A _ _ _> _> _>"]


@pytest.mark.parametrize("cmd", SMALL)
def test_small_steps_are_for_humans_only(cmd):
    for origin in ("llm", "planner"):
        with pytest.raises(Refusal, match="not_allowed"):
            resolve(cmd, world(), origin)
        assert resolve(cmd, world(), origin, allow_small=True).small
    assert resolve(cmd, world(), "human").small
    with pytest.raises(TypeError):
        resolve(cmd, world())                                               # origin is never guessed


def test_big_commands_are_not_small_and_stop_always_works():
    assert not resolve("<GO _ <in _ _ <field _ _ middle _ _> _> _>", world(), "llm").small
    assert resolve("<STOP _ _ _>", WorldState(None), "llm").action == "STOP"


def test_grab_knows_the_next_target_only_as_a_hint():
    w, grab = world(red=(0.2, 0.1)), "<GRAB <can red _ _ _ _> _ _>"
    assert resolve(grab, w, "llm").hint_xy is None
    assert resolve(grab, w, "llm", GOAL_A).hint_xy == pytest.approx((-0.75 + CAN_R + 0.05, 0.0))
    assert resolve(grab, w, "llm", "<RELEASE _ _ _>").hint_xy is None
    assert resolve(grab, w, "llm", "<TRANSPORT nonsense>").hint_xy is None


# -- robot and gripper as reference ------------------------------------------------------------------------------------
def test_paths_follow_the_robots_own_axes():
    w = world((0.1, 0.0, math.pi / 2))
    for rel, xy in (("in_front_of", (0.1, 0.2)), ("behind", (0.1, -0.2)), ("left_of", (-0.1, 0.0)),
                    ("right_of", (0.3, 0.0))):
        o = resolve(f"<GO _ <{rel} 20cm _ <you _ _ _ _ _> _> _>", w, "human")
        assert o.target_xy == pytest.approx(xy)
        assert not check(o, w).done and check(o, world((*xy, 0.0))).done


def test_gripper_goes_in_front_of_a_can():
    o = resolve("<GO <gripper _ _ _ _ _> <in_front_of 5cm _ <can blue _ _ _ _> _> _>", world(blue=(0.5, 0.0)), "llm")
    assert o.subject == "gripper" and o.target_yaw == pytest.approx(0.0)
    assert o.target_xy == pytest.approx((0.5 - CAN_R - 0.05 - 0.04, 0.0))
    assert check(o, world((o.target_xy[0] - 0.135, 0.0, 0.0), blue=(0.5, 0.0))).done


def test_face_and_look():
    o = resolve("<FACE _ <at _ _ <goal _ A _ _ _> _> _>", world(), "human")
    assert not check(o, world()).done and check(o, world((0, 0, math.pi))).done
    o = resolve("<LOOK _ <at _ _ <can red _ _ _ _> _> _>", world(red=(0.2, 0.2)), "human")
    w = world(red=(0.2, 0.2))
    w.head_pan_deg = 45.0
    assert check(o, w).done


# -- properties --------------------------------------------------------------------------------------------------------
def _random_world(rng, carried=None):
    pts = []
    while len(pts) < 5:
        p = (rng.uniform(-0.6, 0.6), rng.uniform(-0.28, 0.28))
        if all(math.dist(p, q) > 0.2 for q in pts):
            pts.append(p)
    w = WorldState((*pts[4], rng.uniform(-math.pi, math.pi)), dict(enumerate(pts[:4])), {k: 0.0 for k in range(4)})
    if carried is not None:
        w.carried = carried
        w.cans[carried] = body_thing("gripper", w.pose).xy
    return w


def test_every_resolved_target_fulfils_its_own_check():
    rng, n = random.Random(1), 0
    anchors = ["can red _ _ _ _", "goal _ A _ _ _", "goal _ B _ _ _", "rail _ long _ _ <left_of _ _ <goal _ A _ _>>",
               "corner _ _ _ _ <right_of _ _ <goal _ B _ _>>", "field _ _ middle _ _"]
    for _ in range(1500):
        rel = rng.choice(["at", "in", "left_of", "right_of", "beside", "in_front_of", "behind"])
        cmd = f"<TRANSPORT _ <{rel} {rng.choice(['_', 'near', '12cm'])} _ <{rng.choice(anchors)}> _> _>"
        w = _random_world(rng, carried=B)
        try:
            o = resolve(cmd, w, "llm")
        except (Refusal, MeaningError):
            continue
        n += 1
        yaw = rng.uniform(-math.pi, math.pi)
        x, y = o.target_xy
        w.pose = (x - 0.135 * math.cos(yaw), y - 0.135 * math.sin(yaw), yaw)
        assert check(o, w).done, (cmd, o.target_xy)
    assert n > 400


def test_descriptions_of_cans_are_true_when_read_back():
    rng = random.Random(2)
    for _ in range(300):
        w = _random_world(rng)
        for k, xy in w.cans.items():
            s = statement(can_thing(k, xy), w)
            v = parse(render(s))
            place = {p.replace("target.", "object.place.", 1): x for p, x in v.items()
                     if p.startswith("target.") and ".place." not in p and "anchor2" not in p}
            if v["target.anchor.place.relation"] == "_":            # filters nest one level less than targets
                assert find(v | place, "object.", w).can == k


def test_fixed_places_have_distinct_descriptions():
    for cls, n in (("corner", 4), ("goal", 2), ("half", 2)):
        things = [t for t in PLACES if t.cls == cls]
        assert len(things) == n and len({render(statement(t, world())) for t in things}) == n


# -- reports, questions, bridge ----------------------------------------------------------------------------------------
def test_red_can_to_goal_a_as_a_conversation():
    w = world(red=(0.2, 0.1))
    order, rep = receive("<GRAB <can red _ _ _ _> _ _>", w, "llm", GOAL_A)
    assert rep[0].startswith("<RUNNING _ <IS <can red ") and not check(order, w).done
    w = carrying(R, (0.2, 0.1), math.pi)
    assert check(order, w).done
    assert render(success_statement(order, w)) == "<IS <can red _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>"
    order, _ = receive(GOAL_A, w, "llm")
    w = carrying(R, order.target_xy, math.pi)
    assert check(order, w).done
    assert render(success_statement(order, w)) == "<IS <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>"
    order, _ = receive("<RELEASE _ _ _>", w, "llm")
    w.carried = None
    assert check(order, w).done
    assert render(statement(can_thing(R, w.cans[R]), w)) == "<IS <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>"


def test_questions():
    w = carrying(R, (0.2, 0.0), blue=(0.7125, 0.3625))
    assert answer("<IS <can ? _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>", w) == [
        "<IS <can red _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>"]
    assert answer("<IS <can blue _ _ _ _> ?>", w) == [
        "<IS <can blue _ _ _ _> <in _ _ <corner _ _ _ _ <left_of _ _ <goal _ B _ _>>> _>>"]
    assert answer("<FACES <me _ _ _ _ _> ?>", w) == ["<FACES <me _ _ _ _ _> <at _ _ <goal _ B _ _ _> _>>"]
    assert answer("<IS ? <in _ _ <gripper _ _ _ _ _> _>>", world()) == [
        "<IS <nothing _ _ _ _ _> <in _ _ <gripper _ _ _ _ _> _>>"]
    assert answer("<IS <can green _ _ _ _> ?>", w) == ["<FAILED not_found <IS <can green _ _ _ _> _>>"]


def test_world_from_e3a_with_the_real_contracts():
    np = pytest.importorskip("numpy")
    from robot.planner.contracts import CaptureState, E3aState
    st = E3aState(np.array([0.1, 0.0, 0.0]), True, np.eye(3) * 0.0025, np.array([[0.3, 0], [0, 0.3], [9, 9], [np.nan, 0]]),
                  np.array([True, True, False, True]), np.array([0, 30, 0, 0]))
    w = world_from_e3a(st, CaptureState(pixel_target_in_pusher=True), active_can=0)
    assert set(w.cans) == {0, 1} and w.carried == 0 and w.pose == (0.1, 0.0, 0.0)
    assert w.sigma(1) > w.sigma(0) and w.pose_sigma == pytest.approx(0.05)
    lost = SimpleNamespace(**(vars(st) | {"pose_valid": False, "sigma_pos": 1.0, "sigma_yaw_deg": 90.0}))
    assert world_from_e3a(lost).pose is None


def test_slot_order_is_the_interface():
    names = slots(BLOCKS["action"])
    assert names[0] == "action" and names[14] == "target.relation" and names[35] == "avoid.class" and len(names) == 40


def test_a_can_to_be_avoided_that_is_not_on_the_map_is_reported_not_refused():
    w = WorldState(pose=(0.0, 0.0, 0.0), cans={0: (0.4, 0.0)})
    o, reports = receive("<GRAB <can red _ _ _ _> _ <can blue _ _ _>>", w, "llm")
    assert o.can == 0 and o.avoid == (2,) and o.avoid_unseen and reports[1:] == ["<RUNNING not_found <IS <can blue _ _ _ _> ?>>"]
    parse(reports[1])
    w.cans[2] = (0.0, 0.3)
    o, reports = receive("<GRAB <can red _ _ _ _> _ <can blue _ _ _>>", w, "llm")
    assert o.avoid == (2,) and not o.avoid_unseen and len(reports) == 1
    del w.cans[0]                                           # the can to be grabbed is still needed
    assert receive("<GRAB <can red _ _ _ _> _ <can blue _ _ _>>", w, "llm") == (None, ["<FAILED not_found _>"])


# -- asking the robot and searching (concept 9.5) -------------------------------------------------------------------------
def test_seen_is_the_picture_and_is_the_map():
    w = WorldState((0.0, 0.0, 0.0), {0: (0.3, 0.1), 2: (-0.66, 0.0)}, seen=frozenset({0}))
    at_a = "<in_front_of near _ <goal _ A _ _ _> _>"
    assert answer("<IS <can ? _ _ _ _> ?>", w)[1] == f"<IS <can blue _ _ _ _> {at_a}>" and len(answer("<IS <can ? _ _ _ _> ?>", w)) == 2
    assert [t.split()[2] for t in answer("<SEEN <can ? _ _ _ _> ?>", w)] == ["red"]
    assert answer("<SEEN <can red _ _ _ _> ?>", w)[0].startswith("<SEEN <can red _ _ _ _> <in _ _ <half ")
    assert answer("<SEEN <can blue _ _ _ _> ?>", w) == ["<FAILED not_found <SEEN <can blue _ _ _ _> _>>"]       # only remembered
    assert answer(f"<IS <can ? _ _ _ _> {at_a}>", w) == [f"<IS <can blue _ _ _ _> {at_a}>"]
    assert answer(f"<IS <can ? _ _ _ _> {at_a.replace(' A ', ' B ')}>", w)[0].startswith("<FAILED not_found ")
    assert all(parse(t) for q in ("<IS <can ? _ _ _ _> ?>", "<SEEN <can green _ _ _ _> ?>") for t in answer(q, w))


def test_how_far_is_the_free_space_in_between():
    w = WorldState((0.0, 0.0, 0.0), {0: (0.40, 0.0)})
    d = parse(answer("<IS <me _ _ _ _ _> <at ? _ <can red _ _ _ _> _>>", w)[0])["target.distance"]
    assert d.endswith("cm") and 10 < int(d[:-2]) < 35
    assert answer("<IS <me _ _ _ _ _> <at ? _ <can blue _ _ _ _> _>>", w)[0].startswith("<FAILED not_found ")


def test_a_robot_that_is_lost_says_so_instead_of_guessing():
    w = WorldState(None, {0: (0.3, 0.1)}, seen=frozenset({0}))
    for q in ("<IS <can red _ _ _ _> ?>", "<SEEN <can ? _ _ _ _> ?>", "<IS <me _ _ _ _ _> ?>", "<IS <me _ _ _ _ _> <at ? _ <can red _ _ _ _> _>>"):
        assert answer(q, w)[0].startswith("<FAILED pose_unknown "), q


@pytest.mark.parametrize("bad", ["<IS <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _>>", "<GRAB <can red _ _ _ _> _ _>", "<IS <can red _ middle _ _> ?>",
                                 "<SEEN <me _ _ _ _ _> ?>"])
def test_what_is_no_question(bad):
    with pytest.raises(MeaningError):
        answer(bad, WorldState((0.0, 0.0, 0.0), {0: (0.3, 0.1)}))


def test_search_is_for_an_llm_and_for_cans_only():
    w = WorldState(None, {})
    assert resolve("<SEARCH <can red _ _ _ _> _ _>", w, "llm").can == 0 and not resolve("<SEARCH <can red _ _ _ _> _ _>", w, "llm").small
    assert resolve("<SEARCH <can _ _ _ _ _> _ _>", w, "llm").can is None
    for bad in ("<SEARCH <goal _ A _ _ _> _ _>", "<SEARCH <can _ _ _ nearest _> _ _>", "<SEARCH <can red _ _ _ <in_front_of _ _ <goal _ A _ _>>> _ _>"):
        with pytest.raises(MeaningError):
            resolve(bad, w, "llm")
    with pytest.raises(Refusal, match="precondition"):
        resolve("<SEARCH <can red _ _ _ _> _ _>", WorldState((0.0, 0.0, 0.0), {1: (0.1, 0.0)}, carried=1), "llm")


def test_setting_down_needs_no_position():
    w = WorldState(None, {0: (0.3, 0.0)}, {}, 0)
    assert resolve("<RELEASE _ _ _>", w, "llm").can == 0
    with pytest.raises(Refusal):
        resolve("<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>", w, "llm")


def test_the_can_in_the_gripper_can_be_named_without_being_on_the_map():
    w = WorldState((0.2, 0.1, 0.0), {0: (0.5, 0.2)}, {}, 3)
    for name in ("<can yellow _ _ _ _>", "_"):
        assert resolve(f"<TRANSPORT {name} <in_front_of near _ <goal _ A _ _ _> _> _>", w, "llm").can == 3
    with pytest.raises(Refusal, match="another can"):
        resolve("<TRANSPORT <can red _ _ _ _> <in_front_of near _ <goal _ A _ _ _> _> _>", w, "llm")
