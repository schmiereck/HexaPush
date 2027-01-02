"""What is said after a failure in bench/look_again_pictures.py."""
from bench.look_again_pictures import Outside

PLAN = ["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ x _>", "<RELEASE _ _ _>"]
KNOWN, ME = {0: (0.5, 0.0), 1: (0.4, 0.3), 2: (0.1, 0.1), 3: (0.3, 0.0)}, (0.0, 0.0)
go = lambda c: f"<GO _ <beside near _ <can {c} _ _ _ _> _> _>"


def test_two_new_views_then_it_ends():
    for arm, first, second in (("orient", "<ORIENT _ _ _>", "<ORIENT _ _ _>"), ("beside", go("green"), go("blue")), ("near", go("blue"), go("yellow"))):
        o = Outside(arm, PLAN, 0)
        assert o.says("not_found", PLAN[0], None, KNOWN, ME) == [first, *PLAN] and o.says("not_found", PLAN[0], None, KNOWN, ME) == [second, *PLAN]
        assert o.says("not_found", PLAN[0], None, KNOWN, ME) == []


def test_a_place_out_of_reach_is_no_view_and_other_failures_are_tried_again():
    o = Outside("beside", PLAN, 0)
    o.says("not_found", PLAN[0], None, KNOWN, ME)
    assert o.says("unreachable", go("green"), None, KNOWN, ME) == [go("blue"), *PLAN] and o.views == 1
    assert o.says("lost", PLAN[1], None, KNOWN, ME) == PLAN and o.says("unreachable", PLAN[1], 0, KNOWN, ME) == PLAN[1:]
    assert o.says("lost", PLAN[1], None, KNOWN, ME) == []
    assert Outside("beside", PLAN, 0).says("not_found", PLAN[0], None, {0: ME}, ME) == ["<ORIENT _ _ _>", *PLAN]
