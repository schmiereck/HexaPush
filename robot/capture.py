"""One place for "target can in the pusher", used by live_fsm and bench/sim_obstacle (--real-capture).

Per step: capture_vote (pixel bit or learned head, color gate), then 3 of the last 8 steps while searching / grabbing.
While pushing the vote of the single step counts; while releasing and homing it is always False.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PUSH = ("push_goal", "push_point")
OFF = ("release", "reback", "home", "home_face", "done")


def pixel_strong_fires(px_hist: list[bool], dist_hist: list[int], need: int, max_dist: int = -1) -> bool:
    """--capture-pixel-strong: Pixel-Bit in mindestens `need` der letzten Schritte. Mit max_dist >= 0 zusaetzlich:
    das Entfernungsfeld des Codes (dist, Bits 4-5) liegt in jedem dieser Schritte bei hoechstens max_dist.
    ab2 Gelb 1797270307: Pixel 8/8 bei dist=2, Gelb 0,33 m entfernt -> Fehlfang (Nutzer 2026-12-14)."""
    if need <= 0 or sum(px_hist) < need:
        return False
    return max_dist < 0 or all(dd <= max_dist for dd in dist_hist)


def head_votes_fire(head_hist: list[bool], need: int) -> bool:
    """--capture-head-votes: Fang, wenn der gelernte Kopf allein (p >= thr, ohne Pixel-Bit) in mindestens `need`
    der letzten --capture-window Schritte die Zieldose im Schieber sieht; need <= 0 = aus. vs4 Gelb 1797368656 /
    vc1 Gelb 1797404508: Kopf p 0,96/0,84 bzw. 0,80/0,72, Pixel-Bit aus -> Fang 9 bzw. 14 Schritte zu spaet.
    Nachspielen 171 Gate-Episoden: kein neuer Fehlfang (Nutzer 2026-12-16, Variante c)."""
    return need > 0 and sum(head_hist) >= need


def capture_vote(pixel_cip: bool, learned_p: np.ndarray | None, target_can: int, thr: float,
                 pixel_gate: float | None = None, head_needs_pixel: bool = False) -> tuple[bool, bool]:
    """Stimme fuer 'Dose im Schieber' in der Fang-Abstimmung: Pixel-Bit (safety_v2.x) ODER gelernter Kopf.

    Wirkt nur auf den Phasenwechsel Fang -> Heimweg in live_fsm; die Sicherheitsbits und damit die Eingabe der
    bewiesenen FSM bleiben unveraendert. Gibt (Stimme, gelernte Stimme) zurueck.
    pixel_gate: Farb-Gate (s18: Pixel-Bit ist nicht farbgebunden und "fing" zweimal die falsche Dose) - das Pixel-Bit
    zaehlt nur, wenn der Kopf fuer die Zieldose p >= pixel_gate sagt. Ohne Kopf-Ausgabe wirkt das Gate nicht.
    """
    learned = bool(learned_p is not None and float(learned_p[target_can]) >= thr)
    if head_needs_pixel:   # h4 Gelb / h6 Gruen: Kopf allein fing 16-26 cm vor der Dose
        learned = learned and bool(pixel_cip)
    pixel = bool(pixel_cip)
    if pixel_gate is not None and learned_p is not None:
        pixel = pixel and float(learned_p[target_can]) >= pixel_gate
    return pixel or learned, learned


def head_thresholds(answer: dict, given: float | None = None) -> np.ndarray:
    """[4] threshold per can colour for the learned head: the value given by hand, else what policy_server names (hexa_cip)."""
    t = given if given is not None else answer.get("thr_color", answer["thr"])
    return np.broadcast_to(np.asarray(t, np.float32), (4,)).copy()


@dataclass
class CaptureParams:
    window: int = 8
    votes: int = 3
    pixel_gate: float | None = None
    gate_colors: tuple[int, ...] = (0, 1, 2, 3)
    head_needs_pixel: bool = False
    head_votes: int = 0
    pixel_strong: int = 0
    pixel_strong_maxdist: int = -1


class CaptureVote:
    def __init__(self, params: CaptureParams):
        self.p = params
        self.clear()

    def clear(self) -> None:
        self.cip: list[bool] = []
        self.px: list[bool] = []        # pixel bit without the gate
        self.dist: list[int] = []       # distance field of the code (bits 4-5)
        self.head: list[bool] = []      # learned head alone

    def step(self, pixel: bool, learned_p, tc: int, thr: float | None, code: int, expert, tag: str) -> bool:
        """expert: the running expert (phase, _reback_left); tag: phase tag of the last subgoal."""
        p, gate = self.p, tc in self.p.gate_colors
        cip, _ = capture_vote(pixel, learned_p, tc, 1.0 if thr is None else thr, p.pixel_gate if gate else None,
                              head_needs_pixel=p.head_needs_pixel and gate)
        if expert.phase in PUSH:
            self.clear()
            return bool(cip)
        if expert.phase in OFF or tag in ("release", "reback") or getattr(expert, "_reback_left", 0) > 0:
            self.clear()
            return False
        n = p.window
        self.cip = (self.cip + [bool(cip)])[-n:]
        self.px = (self.px + [bool(pixel)])[-n:]
        self.dist = (self.dist + [(int(code) >> 4) & 3])[-n:]
        self.head = (self.head + [bool(learned_p is not None and thr is not None and float(learned_p[tc]) >= thr)])[-n:]
        return (sum(self.cip) >= p.votes
                or (gate and pixel_strong_fires(self.px, self.dist, p.pixel_strong, p.pixel_strong_maxdist))
                or head_votes_fire(self.head, p.head_votes))
