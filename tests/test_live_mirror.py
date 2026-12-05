"""Spiegeln im Live-Lauf (Nutzer 2026-12-05): Port-Permutation und Aktionstausch sind exakte Involutionen."""

import numpy as np

from robot.live_fsm import _SWAP, MIRROR_PORT
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
)


def _valid_capture(p: np.ndarray) -> np.ndarray:
    """code_v0: Bits 1-6 sind 0 ohne Dose, Bits 8-9 sind 0 ohne Tor."""
    return (((p & 1) == 1) | ((p & 0x7E) == 0)) & ((((p >> 7) & 1) == 1) | ((p & 0x300) == 0))


def _valid_home(p: np.ndarray) -> np.ndarray:
    """h0: Sektor/Distanz von A bzw. B sind 0, wenn das Tor nicht sichtbar ist."""
    return (((p & 1) == 1) | ((p & 0x3E) == 0)) & ((((p >> 6) & 1) == 1) | ((p & 0xF80) == 0))


def test_mirror_is_involution_on_valid_ports_and_keeps_safety_bits():
    p = np.arange(65536)
    for kind, valid in (("capture", _valid_capture), ("home", _valid_home)):
        m = MIRROR_PORT[kind]
        v = valid(p)
        assert np.array_equal(m[m][v], p[v]), kind
        assert np.array_equal(m >> 12, p >> 12), kind          # Sicherheitsbits unveraendert
        assert np.all(valid(m[v])), kind                       # gueltig bleibt gueltig


def test_mirror_examples():
    cap, home = MIRROR_PORT["capture"], MIRROR_PORT["home"]
    # Dose sichtbar, Sektor 4 (leicht links), Distanz 2, Kopf links (pan 1) -> Sektor 3, Kopf rechts (pan 2)
    assert cap[1 | (4 << 1) | (2 << 4) | (1 << 10)] == 1 | (3 << 1) | (2 << 4) | (2 << 10)
    # Tor sichtbar, Peilung 0 (rechts) -> 3 (links)
    assert cap[(1 << 7) | (0 << 8)] == (1 << 7) | (3 << 8)
    # h0: A Sektor 6, B Sektor 1 -> A 1, B 6; Distanzen bleiben
    w = 1 | (6 << 1) | (2 << 4) | (1 << 6) | (1 << 7) | (3 << 10)
    assert home[w] == 1 | (1 << 1) | (2 << 4) | (1 << 6) | (6 << 7) | (3 << 10)


def test_action_swap():
    assert _SWAP[ACTION_TURN_LEFT] == ACTION_TURN_RIGHT and _SWAP[ACTION_TURN_RIGHT] == ACTION_TURN_LEFT
    assert _SWAP[ACTION_ARC_LEFT] == ACTION_ARC_RIGHT and _SWAP[ACTION_LOOK_LEFT] == ACTION_LOOK_RIGHT
    for a in (ACTION_STOP, ACTION_FORWARD, ACTION_LOOK_DOWN, ACTION_LOOK_HOME):
        assert _SWAP[a] == a
    assert np.array_equal(_SWAP[_SWAP], np.arange(13))
