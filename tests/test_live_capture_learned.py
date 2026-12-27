"""Gelernter Schieber-Kopf in der Fang-Abstimmung (Nutzer 2026-12-09, Variante 1): Pixel-Bit ODER Kopf."""

import numpy as np

from robot.capture import capture_vote, head_votes_fire, pixel_strong_fires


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


def test_head_vote_needs_pixel_when_requested():
    p = np.array([0.0, 0.0, 0.0, 0.9])
    assert capture_vote(False, p, 3, 0.5, 0.1) == (True, True)
    assert capture_vote(False, p, 3, 0.5, 0.1, head_needs_pixel=True) == (False, False)
    assert capture_vote(True, p, 3, 0.5, 0.1, head_needs_pixel=True) == (True, True)


def test_pixel_strong_needs_near_distance_when_requested():
    px = [True] * 8
    assert pixel_strong_fires(px, [2] * 8, 8)                       # ohne Entfernungsbedingung wie bisher
    assert not pixel_strong_fires(px, [2] * 8, 8, max_dist=1)       # ab2 Gelb: dist=2 -> kein Fang
    assert not pixel_strong_fires(px, [0] * 7 + [2], 8, max_dist=1)  # ein ferner Schritt reicht zum Blocken
    assert pixel_strong_fires(px, [0, 1] * 4, 8, max_dist=1)
    assert not pixel_strong_fires([True] * 7 + [False], [0] * 8, 8, max_dist=1)
    assert not pixel_strong_fires(px, [0] * 8, 0, max_dist=1)       # Regel aus


def test_head_votes_fire_without_pixel():
    # vc1 Gelb 1797404508: Kopf p 0,80/0,72 in zwei Schritten, Pixel-Bit aus -> mit 2 Kopf-Stimmen gefangen
    assert head_votes_fire([False, False, True, True], 2)
    assert not head_votes_fire([False, False, False, True], 2)


def test_head_votes_off_by_default():
    assert not head_votes_fire([True] * 8, 0)
    assert not head_votes_fire([], 2)
