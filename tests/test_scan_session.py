"""scan_session: Positionsliste, Reihenfolge, Befehle und Abbruch bei Fehlern (ohne Hardware)."""
from __future__ import annotations

from robot import scan_session as ss
from robot.overhead_goto import in_bounds


def test_positions_are_unique_and_drivable() -> None:
    pos = ss.positions()
    assert len(pos) == 6 + 12 + 9
    assert len({p["id"] for p in pos}) == len(pos)
    assert all(in_bounds(p["x"], p["y"]) for p in pos)
    b = {p["id"]: p for p in pos}
    assert (b["B085_y+00"]["x"], b["B085_y+00"]["face"]) == (-0.1, "B")
    assert (b["A035_y-15"]["x"], b["A035_y-15"]["y"], b["A035_y-15"]["face"]) == (-0.4, -0.15, "A")


def test_order_visits_each_position_once_with_short_hops() -> None:
    pos = ss.positions()
    seq = ss.order(pos, (0.0, 0.0))
    assert sorted(p["id"] for p in seq) == sorted(p["id"] for p in pos)
    assert seq[0]["id"] == "B075_y+00"
    faces = [p["face"] for p in seq]
    assert faces == ["B"] * 18 + ["A"] * 9  # nur einmal umdrehen


def test_session_stops_at_first_failure_and_builds_commands() -> None:
    calls = []

    def run(cmd, cwd=None):
        calls.append(cmd)
        return 1 if len(calls) == 3 else 0      # zweites Anfahren schlaegt fehl

    rc = ss.main(["--light", "dark", "--only", "B085_y+00,B095_y+00"], run=run, start_pose=(-0.1, 0.0))
    assert rc == 1 and len(calls) == 3
    goto, scan = calls[0], calls[1]
    assert "--to=-0.1,0.0" in goto and goto[goto.index("--face") + 1] == "B"
    assert scan[scan.index("--pos-id") + 1] == "goalB085_y+00_dark" and "--pans=-22.5,0,22.5" in scan
    assert "--overhead" in scan and "--no-gui" in scan


def test_list_moves_nothing() -> None:
    def run(cmd, cwd=None):
        raise AssertionError("darf nicht laufen")

    assert ss.main(["--light", "lamp_on", "--list"], run=run) == 0
