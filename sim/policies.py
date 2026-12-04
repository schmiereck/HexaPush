"""Einfache Datenstrategien fuer den S1-Generator.

- babble: zufaellige Aktionen mit Haltedauer (eigene Erfahrung ohne Lehrer).
- gt_expert: gescripteter Schieber auf gt_* (nur Simulation; Pruefstein, ob die Aufgabe in der Szene loesbar
  ist, und optionale Vergleichsdaten). Er sieht die Wahrheit, nie die Retina.
"""

from __future__ import annotations

import math

import numpy as np

from .hexapush_sim import CAN_R, TABLE_X, TABLE_Y, HexaPushSim


class Babble:
    def __init__(self, rng: np.random.Generator, hold=(1, 6), p_look=0.15, looks=(9, 10, 11, 12)):
        """looks: the head actions drawn uniformly on a look decision; babble_head (NetResearch 2026-12-04) uses
        p_look 0.35 and looks (9, 10, 9, 10, 11, 12), so the head stays panned more often (LOOK_HOME 1/6)."""
        self.rng, self.hold, self.p_look, self.looks = rng, hold, p_look, tuple(looks)
        self.a, self.left = 0, 0

    def __call__(self, sim: HexaPushSim, obs: dict) -> int:
        if self.left <= 0:
            if self.rng.random() < self.p_look:
                if self.looks == (9, 10, 11, 12):                  # unchanged draw: earlier babble runs reproduce
                    self.a = int(self.rng.integers(9, 13))
                else:
                    self.a = int(self.rng.choice(self.looks))
                self.left = 1
            else:
                self.a = int(self.rng.choice([1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 0]))
                self.left = int(self.rng.integers(self.hold[0], self.hold[1] + 1))
        self.left -= 1
        return self.a


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class GtExpert:
    """Faehrt hinter die Zieldose (auf der Linie Tor -> Dose), richtet sich aus und schiebt zum Tor."""

    def __init__(self, behind=0.24):
        self.behind = behind

    def __call__(self, sim: HexaPushSim, obs: dict) -> int:
        x, y, yaw = sim.robot_pose()
        can = sim.cans_xyz()[sim.target_can, :2]
        goal = np.array([(-1 if sim.target_goal == 0 else 1) * (TABLE_X - 0.02), 0.0])
        u = goal - can
        u /= np.linalg.norm(u) + 1e-9
        rel = sim.to_robot(can)
        held = 0.08 < rel[0] < 0.25 and abs(rel[1]) < 0.035
        if held:
            target = goal
            tr = sim.to_robot(target)
            # Dose zwischen Roboter und Tor halten: Fehler aus Dosen-Querlage und Torrichtung
            e = math.atan2(tr[1], tr[0]) + 2.0 * math.atan2(rel[1], rel[0])
            if abs(e) > 0.5:
                return 5 if e > 0 else 6
            if abs(e) > 0.15:
                return 5 if e > 0 else 6
            return 1
        p = can - self.behind * u
        p = np.clip(p, [-TABLE_X + 0.13, -TABLE_Y + 0.13], [TABLE_X - 0.13, TABLE_Y - 0.13])
        d = np.hypot(*(p - [x, y]))
        if d > 0.03:
            pr = sim.to_robot(p)
            # Umweg um die Dose, falls sie auf dem Weg liegt
            if np.hypot(*rel) < 0.22 and rel[0] > 0 and np.dot(pr, rel) > 0 and abs(rel[1]) < 0.15:
                return 8 if rel[1] > 0 else 7
            e = math.atan2(pr[1], pr[0])
            if abs(e) > 0.35:
                return 3 if e > 0 else 4
            return 1 if abs(e) < 0.12 else (5 if e > 0 else 6)
        e = _wrap(math.atan2(rel[1], rel[0]))
        if abs(e) > 0.12:
            return 3 if e > 0 else 4
        return 1
