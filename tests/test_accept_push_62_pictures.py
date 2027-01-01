"""Rules, scenes and gait of bench/accept_push_62_pictures.py, without pictures and nets."""
import json

import pytest

from bench import accept_push_62_pictures as V
from robot.language.resolver import resolve
from robot.language.world import CAN_COLORS, WorldState


def test_scenes_are_fixed_and_fit_their_set():
    for s in V.SETS:
        t = [V.task(s, i) for i in range(6)]
        assert t[2] == V.task(s, 2) and len({json.dumps(x["scene"], sort_keys=True) for x in t}) == 6
        assert V.task(s, 0, V.PILOT)["scene"] != t[0]["scene"]
        for x in t:
            board = x["commands"][1].startswith("<TRANSPORT _ <in_front_of near _ <goal _ ")
            assert board or s == "point"
            assert (x["marked"] is not None) == (s == "mark") and x["marked"] != x["scene"]["task"] // 2
            assert s != "mark" or x["commands"][0].endswith(f"<can {CAN_COLORS[x['marked']]} _ _ _>>")
            if s == "second":                       # the can that is there counts as there, and not any more when it is pushed away
                sc = x["scene"]
                w = WorldState(tuple(sc["robot"]), {k: tuple(v) for k, v in sc["cans"].items()}, carried=sc["task"] // 2)
                g, xy = resolve(x["commands"][1], w, "planner").goal, sc["cans"][sc["second"]]
                assert V.at_board(g, xy) and not V.at_board(g, (xy[0], 0.16)) and not V.at_board(g, (0.0, 0.0))


def test_every_second_scene_has_another_gait():
    g = [V.gait("goal", i) for i in range(200)]
    assert len(set(g[::2])) == 1 and g[0][0] == 1.0
    assert all(0.75 <= f <= 1.10 and -2 <= y <= 2 for f, y in g[1::2]) and len(set(g[1::2])) == 100


def test_without_a_gyro_the_first_half():
    a, b = V.names("gyro"), V.names("vo")
    assert len(a) == 1050 and len(b) == 525 and set(b) < set(a)


def row(s, there, marked=0.0, first=True):
    d = dict(step=40, there=there, at_14=there, short_cm=0.0, target_cm=3.0, pose_cm=4.0, yaw_deg=1.0)
    return dict(solved=there, marked_cm=marked if s == "mark" else None, foreign_cm=0.0, wrong_capture=False, down=d, help=False, steps=50, gait=1.0, on_map=True,
                first_there=first if s == "second" else None)


OLD = dict(goal=200, rail=70, second=90, point=50, hidden=30, mark=110)
NEW = {**OLD, "goal": 210, "second": 100, "point": 90}


def write(path, net, there, pose, spared=60):
    with path.open("w", encoding="utf-8") as f:
        for s, i in V.names(pose):
            r = row(s, i < there[s] // (1 if pose == "gyro" else 2), 0.0 if i < spared else 9.0)
            print(json.dumps(dict(code="a", net=net, pose=pose, profile="robot_v5", set=s, i=i, **r)), file=f)
    return path


@pytest.mark.parametrize("change, vo, spared, accepted", [
    ({}, {}, 60, True),
    (OLD, {}, 60, False),                                                   # 3: not better
    (dict(goal=183, second=90), {}, 60, False),                             # 1: 17 of 550 is more than 3 points
    (dict(goal=184, second=90), {}, 60, True),
    (dict(rail=59), {}, 60, False),                                         # 2: 11 points at the rail
    (dict(rail=60), {}, 60, True),
    (dict(hidden=19), {}, 60, False),
    (dict(mark=99), {}, 60, False),                                         # 4
    (dict(mark=100), {}, 60, True),
    ({}, {}, 49, False),
    ({}, dict(point=0), 60, False),                                         # 5: 20 more, 45 less than that: 25 of 425
])
def test_every_rule_decides(tmp_path, change, vo, spared, accepted):
    new = {**NEW, **change}
    files = [write(tmp_path / "ng", "new", new, "gyro", spared), write(tmp_path / "nv", "new", {**OLD, **vo}, "vo")]
    old = [write(tmp_path / "og", "old", OLD, "gyro"), write(tmp_path / "ov", "old", OLD, "vo")]
    assert V.report(files, old) == accepted


def test_the_can_that_was_there_has_to_stay():
    assert V.delivered(dict(row("second", True), set="second")) and not V.delivered(dict(row("second", True, first=False), set="second"))


def test_half_a_run_is_not_accepted(tmp_path, capsys):
    f = write(tmp_path / "x", "n", NEW, "gyro")
    assert not V.report([f], [f]) and "vo: NOT COMPLETE" in capsys.readouterr().out
