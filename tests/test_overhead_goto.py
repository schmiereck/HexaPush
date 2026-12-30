"""overhead_goto: Regel und Regelkreis gegen einen verrauschten Schein-Roboter (kein Netz, keine Hardware)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from robot.overhead_goto import GotoConfig, face_yaw, goto, next_move, path_blocked
from sim.safety_detector import ACTION_BACKWARD, ACTION_FORWARD, ACTION_STOP, ACTION_TURN_LEFT, ACTION_TURN_RIGHT


class _World:
    """Bridge + Orakel in einem: Einradmodell mit Streuung wie live (2.4 cm bzw. 20 Grad je Gangzyklus)."""

    def __init__(self, x, y, yaw_deg, seed=0, cans=None):
        self.rng = np.random.default_rng(seed)
        self.x, self.y, self.yaw = x, y, math.radians(yaw_deg)
        self.act, self.t0, self.now = ACTION_STOP, 0.0, 0.0
        self.cans = cans or [None] * 4
        self.fwd = self.rng.uniform(0.028, 0.044)        # je Lauf andere Schrittlaenge (Probe: 3.2-4.2 cm)
        self.rot = math.radians(self.rng.uniform(12, 22))
        self.drift = self.rng.uniform(-0.15, 0.15)        # Seitenzug beim Laufen (rad je Zyklus)

    def sleep(self, s):
        self.now += s

    def apply_action(self, a):
        if self.act != ACTION_STOP:
            c = self.now - self.t0
            if self.act in (ACTION_FORWARD, ACTION_BACKWARD):
                sgn = 1 if self.act == ACTION_FORWARD else -1
                d = sgn * self.fwd * c * self.rng.uniform(0.85, 1.15)
                self.yaw += self.drift * c * 0.3
                self.x += d * math.cos(self.yaw)
                self.y += d * math.sin(self.yaw)
            else:
                sgn = 1 if self.act == ACTION_TURN_LEFT else -1
                self.yaw += sgn * self.rot * c * self.rng.uniform(0.8, 1.2)
                self.x += self.rng.normal(0, 0.004) * c
                self.y += self.rng.normal(0, 0.004) * c
        self.act, self.t0 = a, self.now

    def state(self):
        n = self.rng.normal
        return {"gt_valid": True, "robot_xy_yaw": [self.x + n(0, 0.003), self.y + n(0, 0.003), self.yaw + n(0, 0.015)],
                "cans_xy": self.cans, "cans_valid": [c is not None for c in self.cans]}


def test_next_move_rules() -> None:
    c = GotoConfig()
    assert next_move((0, 0, 0), (0.3, 0, 0), c)[0] == ACTION_FORWARD
    assert next_move((0, 0, 0), (0, 0.3, 0), c)[0] == ACTION_TURN_LEFT
    assert next_move((0, 0, 0), (0, -0.3, 0), c)[0] == ACTION_TURN_RIGHT
    assert next_move((0, 0, 0), (-0.06, 0, 0), c)[0] == ACTION_BACKWARD        # knapp hinter sich: zurueck
    assert next_move((0, 0, 0), (-0.40, 0, 0), c)[0] in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT)
    assert next_move((0, 0, 0), (0.01, 0, 30), c)[0] == ACTION_TURN_LEFT        # am Ort: Richtung
    assert next_move((0, 0, 3), (0.01, 0, 0), c) == (ACTION_STOP, 0.0)
    assert next_move((0, 0, 0), (-0.03, -0.03, 0), c)[0] == ACTION_BACKWARD     # Probe 2: knapp vorbei, nicht umdrehen
    assert next_move((0, 0, 10), (0.04, 0, 0), c)[0] == ACTION_FORWARD
    assert next_move((0, 0, 10), (0.04, 0, 0), c, placed=True)[0] == ACTION_TURN_RIGHT  # nach Ankunft: nur drehen
    a, cyc = next_move((0, 0, 0), (2.0, 0, 0), c)
    assert a == ACTION_FORWARD and cyc == c.max_cycles


def test_face_yaw_points_at_goal_centres() -> None:
    assert face_yaw("B", (0.0, 0.0)) == pytest.approx(0.0)
    assert abs(face_yaw("A", (0.0, 0.0))) == pytest.approx(180.0)
    assert face_yaw("B", (0.45, -0.30)) == pytest.approx(45.0)


@pytest.mark.parametrize("seed", range(12))
def test_goto_converges_from_random_starts(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    w = _World(rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2), rng.uniform(-180, 180), seed=seed)
    tx, ty = rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25)
    res = goto(w, w, (tx, ty, face_yaw("B", (tx, ty))), sleep=w.sleep, log=lambda *_: None)
    assert res["ok"], res
    assert res["err_cm"] <= 4.6 and res["err_deg"] <= 7.0  # nach Ankunft bis 1.5 x tol (Drehen versetzt)
    assert res["moves"] <= 60


def test_goto_refuses_unsafe_targets_and_blocked_paths() -> None:
    w = _World(0.0, 0.0, 0.0)
    assert goto(w, w, (0.0, 0.35, 0.0), sleep=w.sleep, log=lambda *_: None)["reason"] == "target_out_of_bounds"
    assert goto(w, w, (0.70, 0.0, 0.0), sleep=w.sleep, log=lambda *_: None)["reason"] == "target_out_of_bounds"
    w2 = _World(0.0, 0.0, 0.0, cans=[None, [0.20, 0.05], None, None])
    r = goto(w2, w2, (0.40, 0.0, 0.0), sleep=w2.sleep, log=lambda *_: None)
    assert r["reason"] == "can_1_in_path" and r["moves"] == 0 and w2.act == ACTION_STOP
    assert path_blocked((0, 0), (0.4, 0), [None, [0.2, 0.30], None, None], 0.15) is None
    assert path_blocked((-0.095, 0.132), (-0.1, 0.0), [None, None, [-0.039, 0.138], None], 0.15) is None  # Roboter


def test_goto_stops_without_pose() -> None:
    class _Blind(_World):
        def state(self):
            return None

    w = _Blind(0.0, 0.0, 0.0)
    assert goto(w, w, (0.2, 0.0, 0.0), sleep=w.sleep, log=lambda *_: None)["reason"] == "no_pose"


def test_goto_waits_through_a_short_marker_dropout() -> None:
    class _Gap(_World):
        def state(self):
            return None if 5.0 < self.now < 15.0 else super().state()

    w = _Gap(0.0, 0.0, 0.0, seed=3)
    res = goto(w, w, (0.2, 0.1, 0.0), sleep=w.sleep, log=lambda *_: None)
    assert res["ok"], res


def test_goto_gives_up_when_the_robot_does_not_move() -> None:
    """d12 S1 (2026-12-12): the Pi dropped off the network, the commands went nowhere and goto kept sending."""
    class _Dead(_World):
        def apply_action(self, a):
            pass

    w = _Dead(0.0, 0.0, 0.0, seed=1)
    res = goto(w, w, (0.3, 0.0, 0.0), sleep=w.sleep, log=lambda *_: None)
    assert res["reason"] == "robot_not_moving" and res["moves"] <= 6   # pose noise can reset the count once


def test_goto_gives_up_without_progress_when_asked() -> None:
    """vd2 reset 2026-12-23: home_overhead oscillated near the rail and pushed the robot outwards. A robot that moves but
    never gets closer (here: it always slides away) stops with 'no_progress' after stall_moves pulses."""
    class _Away(_World):
        def apply_action(self, a):
            super().apply_action(a)
            self.y += 0.003          # every pulse drifts away from the target at y = 0

    w = _Away(0.0, 0.10, -90.0, seed=2)
    w.fwd = 0.0                      # walking does not move it forward
    res = goto(w, w, (0.0, 0.0, 0.0), sleep=w.sleep, log=lambda *_: None, stall_moves=10)
    assert res["reason"] == "no_progress" and res["moves"] <= 12, res
    w2 = _World(0.0, 0.25, -90.0, seed=2)
    assert goto(w2, w2, (0.0, 0.0, 0.0), sleep=w2.sleep, log=lambda *_: None, stall_moves=10)["ok"]


def test_goto_walks_back_from_a_corner() -> None:
    """vd17b 2026-12-30: after a run the robot stood in the corner beside goal B (0.65, -0.25), outside the safe area.
    goto refused with pose_out_of_bounds; it should turn and walk back to the middle."""
    for seed in range(5):
        w = _World(0.65, -0.25, -53.0, seed=seed)
        res = goto(w, w, (0.0, 0.0, 180.0), sleep=w.sleep, log=lambda *_: None, stall_moves=10)
        assert res["ok"], (seed, res)


def test_goto_stops_when_it_gets_further_out() -> None:
    class _Out(_World):
        def apply_action(self, a):
            super().apply_action(a)
            self.x += 0.03           # every pulse slides further towards the rail

    w = _Out(0.65, 0.0, 0.0, seed=1)
    w.fwd = 0.0
    res = goto(w, w, (0.0, 0.0, 0.0), sleep=w.sleep, log=lambda *_: None)
    assert res["reason"] == "pose_out_of_bounds" and res["moves"] <= 3, res
