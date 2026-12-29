"""What GyroPose and robot.capture get on the real robot, drawn from the truth instead of a picture: the error model NetResearch
measured on live runs (results/obsv2_noise_*.json, scripts/hexa_obsv2_noise.py explains every key).

Assumptions where nothing was measured: a false sighting stays in its place as long as it lasts, and so does the error of a thing that is
reported although it is beyond the edge of the picture or behind another can (measured: 0.56 to 0.70 from step to step); the numbers for the head straight ahead also hold with the head turned; lying cans of every colour
behave like the red one, with more spread between episodes.

From obsv2_noise_v2 on goals are seen in two levels, unsure (0.5 to 0.9) and sure: GyroPose moves the pose with sure ones only, everybody else
counts both. Older files know one level, always sure. The new file also has the errors of the turn taken from the pictures (TurnNoise).
obsv2_noise_v2b: two of three "false" cans are the true can as well, just beyond the edge or hidden behind another one."""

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
GOAL_VIS = (0.0, 0.7, 0.95)             # what the encoder would say: goal not seen, unsure, sure


def visible(rel: np.ndarray, pan: float, tilt: float = 0.0, cover: bool = True) -> np.ndarray:
    """[6] things (robot frame) in the picture; a can behind a nearer one does not count (cover=False: it does)."""
    a, half = math.radians(pan), np.array([CAN_R] * 4 + [GOAL_HALF] * 2)
    x = math.cos(a) * rel[:, 0] + math.sin(a) * rel[:, 1] - LENS_X
    y = -math.sin(a) * rel[:, 0] + math.cos(a) * rel[:, 1]
    b, r = np.degrees(np.arctan2(y, x)), np.maximum(np.hypot(x, y), 0.02)
    c = tilt + PITCH
    lo, hi = np.degrees(np.arctan2(-LENS_Z, r)), np.degrees(np.arctan2(np.array([0.11] * 4 + [0.15] * 2) - LENS_Z, r))
    v = (np.abs(b) < HFOV / 2 + 0.5 * np.degrees(np.arctan2(half, r))) & (hi >= c - FOVY / 2) & (lo <= c + FOVY / 2)
    for k in range(4 if cover else 0):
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


class _Levels:
    """Not seen, unsure, sure: a chain from step to step."""

    def __init__(self, d: dict):
        self.start, self.matrix = np.cumsum(d["start"])[:2], np.cumsum(d["matrix"], axis=1)[:, :2]

    def draw(self, rng, before: int | None) -> int:
        return int(np.searchsorted(self.start if before is None else self.matrix[before], rng.random(), side="right"))


class _Off:
    """The true thing is reported although it is not in view: too close to the middle of the picture."""

    def __init__(self, e: dict):
        self.b, self.b_sd, self.ratio, self.r_sd = (float(e[k]) for k in ("toward_middle_deg", "bearing_sd_deg", "range_ratio", "range_sd"))

    def new(self, rng) -> tuple[str, float, float]:
        return "true", rng.normal(0.0, self.b_sd), math.exp(rng.normal(0.0, self.r_sd))

    def at(self, ghost, off: float, r: float, pan: float) -> tuple[float, float]:
        """off: true bearing from where the head looks."""
        return pan + off - math.copysign(self.b, off) + ghost[1], r * self.ratio * ghost[2]


class _Edge:
    """A goal just out of the picture."""

    def __init__(self, d: dict):
        self.levels, self.near_true, self.max, self.off = _Levels(d["levels"]), d["near_true"], float(d["max_bearing_deg"]), _Off(d["error"])


class _Unseen:
    """A can that is not in view: hidden behind another one, just out of the picture, or away."""

    def __init__(self, d: dict, whole: dict):
        self.p, self.seen, self.missed = float(d["p"]), float(d["p_after_seen"]), float(d["p_after_missed"])
        self.off = _Off(d["error"]) if "error" in d else None
        self.near_true = float(d["near_true"]) if self.off else 0.0
        self.place = _False({**whole, **{k: v for k, v in d.items() if k.startswith("reported_")}}).place


class TurnNoise:
    """Error of the turn from the pictures alone (robot/turn_vo.py) per step, and how far a filter may trust it."""

    def __init__(self, d: dict):
        self.start, self.after = float(d["start_valid"]), [float(m[1]) for m in d["matrix"]]
        self.at, self.error = d["at"], [d["error_deg"][k] for k in ("invalid", "valid")]
        self.sd = [float(d["filter_turn_sd_deg"][k]) for k in ("invalid", "valid")]

    def step(self, rng, before: bool | None) -> tuple[float, bool, float]:
        """before: did the pictures say something in the last step? -> error, do they now, sd for the filter (deg)"""
        ok = bool(rng.random() < (self.start if before is None else self.after[int(before)]))
        return float(np.interp(rng.random(), self.at, self.error[ok])), ok, self.sd[ok]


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
        self.unseen_can = None
        if "hidden" in c["false"]["pusher empty"]:
            self.unseen_can = [{n: _Unseen(c["false"][w][n], c["false"][w]) for n in ("hidden", "edge", "away")} for w in ("pusher empty", "another can in the pusher")]
            self.can_edge = [float(c["false"][w]["edge"]["max_bearing_deg"]) for w in ("pusher empty", "another can in the pusher")]
        self.false_goal = [[_False(g[w]["false"][m]) for m in "AB"] for w in ("no_can", "with_can")]
        self.two_levels = "edge" in g["no_can"]["false"]
        if self.two_levels:
            self.goal_levels = [[_Levels(g[w][n]["levels"]) for n in GOAL_CLASSES] for w in ("no_can", "with_can")]
            self.away = [[_Levels(g[w]["false"][m]["levels"]) for m in "AB"] for w in ("no_can", "with_can")]
            self.edge = [_Edge(g[w]["false"]["edge"]) for w in ("no_can", "with_can")]
        self.turn = TurnNoise(d["turn_pictures"]) if "turn_pictures" in d else None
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
        self.level, self.where = [0, 0], [None] * 6             # goals in two levels: the last one; view, hidden, edge or away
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
        open_view = visible(rel, pan, tilt, cover=False) if m.unseen_can else None
        pos, vis, bearing = np.zeros((6, 2)), np.zeros(6), np.full(6, np.nan)
        for i in range(6):
            r, b = math.hypot(*rel[i]), math.degrees(math.atan2(rel[i, 1], rel[i, 0]))
            f = m.false_can[int(held)] if i < 4 else m.false_goal[int(held)][i - 4]
            if i >= 4 and m.two_levels:
                at, vis[i] = self._goal(i - 4, r, b, bool(inside[i]), held, pan, f)
                if vis[i] > 0:
                    a = math.radians(at[0])
                    pos[i], bearing[i] = (at[1] * math.cos(a), at[1] * math.sin(a)), at[0]
                continue
            if inside[i]:
                if i >= 4:
                    w = m.goal[int(held)][int(np.searchsorted(GOAL_BORDERS, r, side="right"))]
                elif in_pusher[i]:
                    w = m.can_lying_held if lying[i] else m.can_held
                else:
                    w = m.can_lying if lying[i] else m.can[i][int(np.searchsorted(CAN_BORDERS, r, side="right"))]
                p = w.p if not self.inside[i] else w.seen if self.on[i] else w.missed
                at = self._seen(i, w, r, b, pan, self.scale if self.scale is not None and i >= 4 and held else w.scale)
                self.ghost[i] = None
                if i < 4:
                    self.where[i] = "view"
            elif i < 4 and m.unseen_can:
                p, at = self._unseen(i, r, b, bool(open_view[i]), int(held), pan)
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

    def _seen(self, i: int, w: _Row, r: float, b: float, pan: float, scale: float) -> tuple[float, float]:
        """Where a thing in the picture is reported: bearing (deg), distance."""
        rng = self.rng
        self.z_b[i] = w.b_rho * self.z_b[i] + math.sqrt(1 - w.b_rho ** 2) * rng.standard_normal()
        self.z_r[i] = w.r_rho * self.z_r[i] + math.sqrt(1 - w.r_rho ** 2) * rng.standard_normal()
        e = rng.normal(0.0, w.sd_gross) if rng.random() < w.p_gross else w.b_run * self.run_b[i] + w.b_sd * self.z_b[i]
        return pan + scale * math.remainder(b - pan, 360.0) + w.bias + e, r * w.ratio * math.exp(w.r_run * self.run_r[i] + w.r_sd * self.z_r[i])

    def _goal(self, g: int, r: float, b: float, inside: bool, held: bool, pan: float, false: _False) -> tuple[tuple[float, float] | None, float]:
        """One goal in two levels -> (bearing in deg, distance), what the encoder says (GOAL_VIS)."""
        m, rng, h, i, off = self.m, self.rng, int(held), g + 4, math.remainder(b - pan, 360.0)
        edge = m.edge[h]
        k = int(np.searchsorted(GOAL_BORDERS, r, side="right"))
        where = "view" if inside else "edge" if abs(off) < edge.max else "away"
        chain = {"view": m.goal_levels[h][k], "edge": edge.levels, "away": m.away[h][g]}[where]
        if where != self.where[i]:
            self.ghost[i] = None
        level = self.level[g] = chain.draw(rng, self.level[g] if where == self.where[i] else None)
        self.where[i] = where
        if inside:
            w = m.goal[h][k]
            at = self._seen(i, w, r, b, pan, self.scale if self.scale is not None and held else w.scale)
        elif level == 0:
            self.ghost[i] = at = None
        else:
            if self.ghost[i] is None:                           # a new one: the true board with its own error, or a place that is not there
                true = where == "edge" and rng.random() < edge.near_true[level - 1]
                self.ghost[i] = edge.off.new(rng) if true else false.place(rng)
            at = self.ghost[i]
            if at[0] == "true":
                at = edge.off.at(at, off, r, pan)
        return at, GOAL_VIS[level]

    def _unseen(self, i: int, r: float, b: float, hidden: bool, h: int, pan: float) -> tuple[float, tuple[float, float]]:
        """A can that is not in view -> chance that one is reported now, and where."""
        off = math.remainder(b - pan, 360.0)
        where = "hidden" if hidden else "edge" if abs(off) < self.m.can_edge[h] else "away"
        u = self.m.unseen_can[h][where]
        p = u.p if where != self.where[i] else u.seen if self.on[i] else u.missed
        if where != self.where[i] or self.ghost[i] is None:
            self.ghost[i] = u.off.new(self.rng) if self.rng.random() < u.near_true else u.place(self.rng)
        self.where[i] = where
        g = self.ghost[i]
        return p, u.off.at(g, off, r, pan) if g[0] == "true" else g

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


__all__ = ["PerceptNoise", "EpisodeNoise", "TurnNoise", "visible"]
