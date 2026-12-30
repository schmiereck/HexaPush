"""The rules and scenes of bench/accept_avoid.py, without pictures and nets."""
import json

import pytest

from bench import accept_avoid as V
from robot.language.world import CAN_COLORS


def test_scenes_are_new_go_to_a_goal_and_have_a_mark():
    a = [V.task("mark", i) for i in range(12)]
    assert a[3] == V.task("mark", 3) and len({json.dumps(t["scene"], sort_keys=True) for t in a}) == 12
    for t in a:
        assert t["commands"][1].startswith("<TRANSPORT _ <in_front_of near _ <goal _ ") and t["commands"][0].endswith(f"<can {CAN_COLORS[t['marked']]} _ _ _>>") and t["marked"] != t["scene"]["task"] // 2
    s = [V.task("same", i) for i in range(4)]
    assert all(t["marked"] is None and t["commands"][0].endswith("_ _>") for t in s) and len({json.dumps(t["scene"], sort_keys=True) for t in s}) == 4


def row(there=True, marked=0.0, steps=50):
    d = dict(step=40, there=there, at_14=there, short_cm=0.0, target_cm=3.0, pose_cm=4.0, yaw_deg=1.0)
    return dict(solved=there, marked_cm=marked, marked_held=False, foreign_cm=0.0, wrong_capture=False, down=d, help=False, wrong_set_down=not there, steps=steps,
                reason="DONE", blocked=0, grip=[5, 5, 0], regrabs=0, log=["DONE"], avoid_net_steps=0, handed_over=0)


def results(there, solved, steps=50):
    """So many at the goal, so many of them with the marked can left alone."""
    return {"mark": {i: row(i < there, 0.0 if i < solved else 9.0) for i in range(400)}, "same": {i: row(marked=None, steps=steps) for i in range(48)}}


def write(path, net, sets, pose):
    more = dict(code="a", net=net, pose=pose, profile="robot_v4")
    path.write_text("".join(json.dumps({**more, **r, "set": s, "i": i}) + "\n" for s, rows in sets.items() for i, r in rows.items()), encoding="utf-8")
    return path


@pytest.mark.parametrize("gyro, vo, accepted", [
    ((260, 110), (260, 110), True),                 # 5 points less often at the goal are allowed, in both modes
    ((259, 110), (260, 110), False),
    ((260, 110), (259, 110), False),
    ((290, 79), (290, 110), False),                  # solved 7 : 0, p 0.016
    ((290, 110), (290, 110, 51), False),            # without a mark one step more
])
def test_every_rule_in_both_modes(tmp_path, gyro, vo, accepted):
    new = [write(tmp_path / "ng", "new", results(*gyro), "gyro"), write(tmp_path / "nv", "new", results(*vo), "vo")]
    old = [write(tmp_path / "og", "old", results(280, 72), "gyro"), write(tmp_path / "ov", "old", results(280, 72), "vo")]
    assert V.report(new, old) == accepted


def test_half_a_run_is_not_accepted(tmp_path, capsys):
    f = write(tmp_path / "x", "n", results(280, 100), "gyro")
    assert not V.report([f], [f]) and "vo: NOT COMPLETE" in capsys.readouterr().out
