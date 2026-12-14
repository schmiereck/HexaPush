"""Gelernter Schieber-Kopf in der Fang-Abstimmung (Nutzer 2026-12-09, Variante 1): Pixel-Bit ODER Kopf."""

import numpy as np

from robot.live_fsm import capture_vote, timeout_fails


def test_pixel_bit_alone_still_votes():
    assert capture_vote(True, None, 0, 0.5) == (True, False)
    assert capture_vote(False, None, 0, 0.5) == (False, False)


def test_learned_head_votes_for_target_can_only():
    p = np.array([0.9, 0.1, 0.1, 0.1], np.float32)
    assert capture_vote(False, p, 0, 0.5) == (True, True)
    # Kopf sieht Rot im Schieber, Ziel ist Gruen -> keine Stimme
    assert capture_vote(False, p, 1, 0.5) == (False, False)


def test_threshold_is_inclusive_and_pixel_bit_wins():
    p = np.array([0.5, 0.0, 0.0, 0.0], np.float32)
    assert capture_vote(False, p, 0, 0.5) == (True, True)
    assert capture_vote(False, p, 0, 0.51) == (False, False)
    assert capture_vote(True, p, 0, 0.51) == (True, False)


def test_pixel_gate_blocks_wrong_can():
    # s18: Pixel-Bit feuert bei falscher Dose, Kopf sagt fuer die Zieldose p klein -> keine Stimme
    p = np.array([0.0, 0.0, 0.05, 0.0], np.float32)
    assert capture_vote(True, p, 2, 0.5, pixel_gate=0.2) == (False, False)
    p[2] = 0.3
    assert capture_vote(True, p, 2, 0.5, pixel_gate=0.2) == (True, False)
    # ohne Gate: altes Verhalten
    assert capture_vote(True, np.zeros(4, np.float32), 2, 0.5) == (True, False)
    # ohne Kopf-Ausgabe wirkt das Gate nicht
    assert capture_vote(True, None, 2, 0.5, pixel_gate=0.2) == (True, False)


def test_timeout_capture_rule():
    # alt: am letzten Schritt reicht 1 Stimme fuer den Heimweg, nur 0 Stimmen = capture_failed
    assert timeout_fails(0, True, False, None) is True
    assert timeout_fails(1, True, False, None) is False
    # --no-timeout-capture: unter --capture-votes Stimmen = capture_failed
    assert timeout_fails(1, True, False, 3) is True
    assert timeout_fails(2, True, False, 3) is True
    assert timeout_fails(3, True, False, 3) is False
    # nur am letzten Schritt, und --home-without-capture hat Vorrang
    assert timeout_fails(0, False, False, 3) is False
    assert timeout_fails(0, True, True, 3) is False


def test_nudge_room_measures_the_way_to_the_rail_in_driving_direction():
    import math
    from robot.live_fsm import nudge_room_m
    st = {"gt_valid": True, "robot_xy_yaw": [-0.63, -0.15, math.pi], "cans_xy": [None, None, None, [-0.66, -0.13]],
          "cans_valid": [False, False, False, True]}
    assert abs(nudge_room_m(st, 3) - 0.09) < 1e-6          # f09 Lauf 4: Dose 9 cm vor der Bande
    st["robot_xy_yaw"] = [-0.63, -0.15, 0.0]                 # von der Bande weg: viel Platz
    assert nudge_room_m(st, 3) > 1.0
    st["cans_valid"][3] = False                              # Dose nicht gesehen: 13 cm vor dem Roboter
    st["robot_xy_yaw"] = [0.0, 0.20, math.pi / 2]
    assert abs(nudge_room_m(st, 3) - 0.07) < 1e-6
    assert nudge_room_m({"gt_valid": False, "robot_xy_yaw": [0, 0, 0]}, 3) is None
    assert nudge_room_m(None, 3) is None


def test_head_vote_needs_pixel_when_requested():
    p = np.array([0.0, 0.0, 0.0, 0.9])
    assert capture_vote(False, p, 3, 0.5, 0.1) == (True, True)
    assert capture_vote(False, p, 3, 0.5, 0.1, head_needs_pixel=True) == (False, False)
    assert capture_vote(True, p, 3, 0.5, 0.1, head_needs_pixel=True) == (True, True)
