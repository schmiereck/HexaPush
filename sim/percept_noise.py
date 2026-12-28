"""What GyroPose and robot.capture get on the real robot, drawn from the truth instead of a picture: the error model NetResearch
measured on live runs (results/obsv2_noise_*.json, scripts/hexa_obsv2_noise.py explains every key).

Assumptions where nothing was measured: a false sighting stays in its place as long as it lasts; the numbers for the head straight
ahead also hold with the head turned; lying cans of every colour behave like the red one, with more spread between episodes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from robot.capture import capture_vote

LENS_X, LENS_Z, PITCH, FOVY = 0.045, 0.14, -7.5, 41.0          # as in the measurement (NetResearch hexa_res.labels)
HFOV = 2 * math.degrees(math.atan(math.tan(math.radians(FOVY / 2)) * 4 / 3))
CAN_R, GOAL_HALF = 0.0375, 0.105
COLORS = ("red", "green", "blue", "yellow")
CAN_CLASSES, CAN_BORDERS = ("14-27", "27-60", "60-125"), (0.27, 0.60)
GOAL_CLASSES, GOAL_BORDERS = ("<30", "30-60", "60-100", ">100"), (0.30, 0.60, 1.0)
HEAD_P = (0.05, 0.3, 0.9)               # a value for each head level of the measurement
LYING_SD = 0.8                          # spread between episodes with a lying can (3 runs measured): assumption
PAN_CIP_DEG = 2.0                       # head turned further: the pusher is out of the picture


def visible(rel: np.ndarray, pan: float, tilt: float = 0.0) -> np.ndarray:
    """[6] things (robot frame) in the picture; a can behind a nearer one does not count."""
    a, half = math.radians(pan), np.array([CAN_R] * 4 + [GOAL_HALF] * 2)
    x = math.cos(a) * rel[:, 0] + math.sin(a) * rel[:, 1] - LENS_X
    y = -math.sin(a) * rel[:, 0] + math.cos(a) * rel[:, 1]
    b, r = np.degrees(np.arctan2(y, x)), np.maximum(np.hypot(x, y), 0.02)
    c = tilt + PITCH
    lo, hi = np.degrees(np.arctan2(-LENS_Z, r)), np.degrees(np.arctan2(np.array([0.11] * 4 + [0.15] * 2) - LENS_Z, r))
    v = (np.abs(b) < HFOV / 2 + 0.5 * np.degrees(np.arctan2(half, r))) & (hi >= c - FOVY / 2) & (lo <= c + FOVY / 2)
    for k in range(4):
        for j in range(4):
            if j != k and r[j] < r[k] and abs(b[j]) < 60 and abs(b[j] - b[k]) < math.degrees(math.atan2(CAN_R, r[j])):
                v[k] = False
    return v


class _Row:
    """One distance class. A value that was not measured there is taken from the next class of the list that has it."""

    def __init__(self, rows: list[dict], i: int):
        order = sorted(range(len(rows)), key=lambda j: (abs(j - i), j))

        def get(*path):
            for j in order:
                v = rows[j]
                for k in path:
                    v = v.get(k) if isinstance(v, dict) else None
                if v is not None:
                    return float(v)
            raise KeyError(path)

        self.p, self.seen = get("p_seen"), get("p_seen_after_seen")
        m = rows[i].get("p_seen_after_missed")                  # not measured: the value that keeps p_seen
        self.missed = float(m) if m is not None else min(1.0, self.p * (1 - self.seen) / max(1 - self.p, 1e-6))
        self.scale, self.bias = get("bearing_deg", "scale"), get("bearing_deg", "bias")
        self.b_run, self.b_sd, self.b_rho = self._split(get("bearing_deg", "sd"), get("bearing_deg", "run_bias_sd"), get("bearing_deg", "rho"))
        self.p_gross, self.sd_gross = get("bearing_deg", "p_gross"), get("bearing_deg", "sd_gross")
        self.ratio = get("range", "ratio")
        self.r_run, self.r_sd, self.r_rho = self._split(get("range", "sd"), get("range", "run_sd"), get("range", "rho"))

    @staticmethod
    def _split(sd: float, run: float, rho: float) -> tuple[float, float, float]:
        """Whole spread -> between runs, within a run, and what is left of the step-to-step correlation within a run."""
        run = min(run, 0.95 * sd)
        within = math.sqrt(sd ** 2 - run ** 2)
        return run, within, float(np.clip((rho * sd ** 2 - run ** 2) / within ** 2, 0.0, 0.98))


class _False:
    def __init__(self, d: dict):
        self.p, self.again, self.new = float(d["p"]), float(d["p_after_false"]), float(d["p_after_none"])
        self.b, self.r = d["reported_bearing_deg_q10_50_90"], d["reported_range_m_q10_50_90"]

    @staticmethod
    def _draw(q, u: float) -> float:
        lo, mid, hi = q
        return float(np.interp(u, (0.0, 0.1, 0.5, 0.9, 1.0), (lo - (mid - lo) / 4, lo, mid, hi, hi + (hi - mid) / 4)))

    def place(self, rng) -> tuple[float, float]:
        return self._draw(self.b, rng.random()), max(0.05, self._draw(self.r, rng.random()))


class PerceptNoise:
    """The measured numbers; `episode()` gives the state of one run."""

    def __init__(self, source: str | Path | dict):
        d = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        if not str(d.get("schema", "")).startswith("HexaObsV2Noise"):
            raise ValueError(f"not an error model: {d.get('schema')}")
        self.made_with = d["made_with"]
        # The pusher numbers hold for one rule only (capture_head_needs_pixel). Files without the key were made with the rule of robot_v1 to v3.
        self.head_needs_pixel = bool(d["cip"].get("head_needs_pixel", True))
        c, g = d["cans"], d["goals"]
        far = [c[n] for n in CAN_CLASSES]
        self.can = [[_Row([c["14-27 by colour"][k], *far], 0), _Row(far, 1), _Row(far, 2)] for k in COLORS]
        self.can_held = _Row([c["in_pusher"], *far], 0)
        self.can_lying = _Row([c["lying red"]["beside, in view"], *far], 0)
        self.can_lying_held = _Row([c["lying red"]["in_pusher"], c["in_pusher"]], 0)
        self.goal = [[_Row([g[w][n] for n in GOAL_CLASSES], i) for i in range(4)] for w in ("no_can", "with_can")]
        self.false_can = [_False(c["false"][w]) for w in ("pusher empty", "another can in the pusher")]
        self.false_goal = [[_False(g[w]["false"][m]) for m in "AB"] for w in ("no_can", "with_can")]
        self.cip = [{case: self._case(d["cip"], k, case) for case in ("standing", "lying", "near", "empty", "other")} for k in range(4)]

    @staticmethod
    def _case(cip: dict, k: int, case: str) -> dict:
        d = next(d for d in (cip[COLORS[k]][case], cip["red"][case], cip["green"][case]) if "matrix" in d)
        sd = LYING_SD if case == "lying" else float(d.get("episode_sd", 0.0))
        near = d.get("dist_le1")
        return dict(start=np.array(d["start"], float), matrix=np.array(d["matrix"], float), sd=sd, near=1.0 if near is None else float(near))

    def episode(self, rng: np.random.Generator, capture, carrying_scale: float | None = None) -> "EpisodeNoise":
        return EpisodeNoise(self, rng, capture, carrying_scale)


class EpisodeNoise:
    """capture: CaptureParams of the profile (which pusher states are a vote). carrying_scale: bearing of the goals with a can in
    the pusher, reported / true, instead of the measured one (training: drawn anew for every episode)."""

    def __init__(self, model: PerceptNoise, rng: np.random.Generator, capture, carrying_scale: float | None):
        self.m, self.rng, self.scale = model, rng, carrying_scale
        self.on, self.inside, self.ghost = np.zeros(6, bool), np.zeros(6, bool), [None] * 6
        self.run_b, self.run_r = rng.standard_normal(6), rng.standard_normal(6)
        self.z_b, self.z_r = rng.standard_normal(6), rng.standard_normal(6)
        self.state, self.case = 0, None
        self.u = {c: rng.standard_normal() for c in ("standing", "lying")}
        self.votes = np.array([[capture_vote(s >= 3, np.full(4, HEAD_P[s % 3]), k, 0.5,
                                             capture.pixel_gate if k in capture.gate_colors else None,
                                             head_needs_pixel=capture.head_needs_pixel and k in capture.gate_colors)[0]
                                for s in range(6)] for k in range(4)])

    # -- cans and goals ----------------------------------------------------------------------------------------------
    def sight(self, rel: np.ndarray, in_pusher: np.ndarray, lying: np.ndarray, pan: float, tilt: float = 0.0):
        """rel [6, 2]: true places of the four cans and goals A, B in the robot frame -> (pos [6, 2], vis [6], bearing [6] deg)."""
        m, rng, held = self.m, self.rng, bool(in_pusher.any())
        inside = visible(rel, pan, tilt)
        inside[:4] |= in_pusher & (abs(pan) < 7.5)
        pos, vis, bearing = np.zeros((6, 2)), np.zeros(6), np.full(6, np.nan)
        for i in range(6):
            r, b = math.hypot(*rel[i]), math.degrees(math.atan2(rel[i, 1], rel[i, 0]))
            f = m.false_can[int(held)] if i < 4 else m.false_goal[int(held)][i - 4]
            if inside[i]:
                if i >= 4:
                    w = m.goal[int(held)][int(np.searchsorted(GOAL_BORDERS, r, side="right"))]
                elif in_pusher[i]:
                    w = m.can_lying_held if lying[i] else m.can_held
                else:
                    w = m.can_lying if lying[i] else m.can[i][int(np.searchsorted(CAN_BORDERS, r, side="right"))]
                p = w.p if not self.inside[i] else w.seen if self.on[i] else w.missed
                self.z_b[i] = w.b_rho * self.z_b[i] + math.sqrt(1 - w.b_rho ** 2) * rng.standard_normal()
                self.z_r[i] = w.r_rho * self.z_r[i] + math.sqrt(1 - w.r_rho ** 2) * rng.standard_normal()
                e = rng.normal(0.0, w.sd_gross) if rng.random() < w.p_gross else w.b_run * self.run_b[i] + w.b_sd * self.z_b[i]
                scale = self.scale if self.scale is not None and i >= 4 and held else w.scale
                at = pan + scale * math.remainder(b - pan, 360.0) + w.bias + e, r * w.ratio * math.exp(w.r_run * self.run_r[i] + w.r_sd * self.z_r[i])
                self.ghost[i] = None
            else:
                p = f.p if self.inside[i] else f.again if self.on[i] else f.new
                self.ghost[i] = at = self.ghost[i] or f.place(rng)
            self.on[i], self.inside[i] = rng.random() < p, inside[i]
            if self.on[i]:
                a = math.radians(at[0])
                pos[i], vis[i], bearing[i] = (at[1] * math.cos(a), at[1] * math.sin(a)), 1.0, at[0]
            else:
                self.ghost[i] = None
        return pos, vis, bearing

    # -- pusher ------------------------------------------------------------------------------------------------------
    def pusher(self, k: int, dist: float, in_pusher: np.ndarray, lying: np.ndarray, pan: float) -> tuple[bool, np.ndarray, int]:
        """k: ordered can, dist: from the body centre -> (pixel bit, head p of the four cans, distance field of the code)."""
        if abs(pan) > PAN_CIP_DEG:
            return False, np.full(4, HEAD_P[0]), 3
        case = ("lying" if lying[k] else "standing") if in_pusher[k] else "other" if in_pusher.any() else "near" if dist < 0.25 else "empty"
        c = self.m.cip[k][case]
        p = (c["start"] if (k, case) != self.case else c["matrix"][self.state]).copy()
        if case in self.u:
            p[self.votes[k]] *= math.exp(c["sd"] * self.u[case])
        self.case, self.state = (k, case), int(self.rng.choice(6, p=p / p.sum()))
        px, head = self.state >= 3, np.full(4, HEAD_P[0])
        head[k] = HEAD_P[self.state % 3]
        return px, head, 1 if px and self.rng.random() < c["near"] else 3


__all__ = ["PerceptNoise", "EpisodeNoise", "visible"]
