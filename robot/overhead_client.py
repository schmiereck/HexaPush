"""Client for the overhead camera oracle (robot/overhead_oracle.py --serve, schema overhead_v1): measurement only.

Invariant: nothing from the oracle flows into code v0 / h0, safety bits or the action choice of the capture phase.
Exception (user 2026-12-13, the home way is a service): live_fsm --home-overhead steers the home phase from the
oracle's pose and can positions (robot/home_overhead.py). Without that flag live_fsm only logs it.
Every call has a short timeout and returns None / [] on any failure, so a missing oracle never stops a run.

World frame "raw_goal_b_plus_x" = the simulation's frame: midpoint (0, 0), goal A at (-0.75, 0), goal B at (+0.75, 0),
yaw in rad, 0 = +x, counter-clockwise. Cans in fixed order [red, green, blue, yellow] = can index 0..3.

summarize() scores an episode with the measures of bench/sim_obstacle.py, so live runs and the benchmark compare
directly: home error (cm to the midpoint, deg to the goal opposite the task goal), foreign can moved (> 2 cm),
target can shoved outside the pusher (> 1 cm in one step), total turning (revolutions).
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any

import numpy as np

SCHEMA = "overhead_v1"
GOALS_XY = np.array([[-0.75, 0.0], [0.75, 0.0]], np.float32)
FOREIGN_MOVED_M, TOUCH_M = 0.02, 0.01


class OverheadClient:
    def __init__(self, url: str = "http://127.0.0.1:5560", timeout: float = 0.05):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, timeout: float | None = None) -> Any:
        try:
            with urllib.request.urlopen(self.url + path, timeout=timeout or self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None

    def health(self) -> dict | None:
        h = self._get("/health", timeout=1.0)
        return h if isinstance(h, dict) and h.get("schema") == SCHEMA else None

    def reset(self, target_can: int) -> bool:
        return self._get(f"/reset?target_can={int(target_can)}", timeout=1.0) is not None

    def state(self, t: float | None = None) -> dict | None:
        s = self._get("/state" if t is None else f"/state?t={t:.3f}")
        return s if isinstance(s, dict) and s.get("schema") == SCHEMA else None

    def events(self, since_t: float) -> list[dict]:
        e = self._get(f"/events?since_t={since_t:.3f}", timeout=1.0)
        if isinstance(e, dict):
            e = e.get("events")
        return e if isinstance(e, list) else []


class DeferredStates:
    """Ground truth per robot frame, queried only once the oracle has processed the matching overhead frame.

    The oracle needs ~100-200 ms per overhead frame, so a /state?t= query made right after a robot capture finds only
    older frames (live d12: dt -80..-160 ms, up to -400 ms). add(t) reserves a slot and asks /state?t= only when t lies
    lag_s in the past; the oracle's ring buffer holds ~16 s at ~10 fps. finish() waits out the lag for the last frames.
    """

    def __init__(self, client: "OverheadClient", lag_s: float = 0.5, clock=time.time, sleep=time.sleep):
        self.client, self.lag_s, self._clock, self._sleep = client, float(lag_s), clock, sleep
        self.snaps: list[dict | None] = []
        self._pending: list[tuple[int, float]] = []

    def add(self, t: float) -> int:
        self.snaps.append(None)
        self._pending.append((len(self.snaps) - 1, float(t)))
        self.poll()
        return len(self.snaps) - 1

    def poll(self) -> None:
        now = self._clock()
        while self._pending and self._pending[0][1] <= now - self.lag_s:
            i, t = self._pending.pop(0)
            self.snaps[i] = self.client.state(t)

    def finish(self) -> list[dict | None]:
        if self._pending:
            rest = self._pending[-1][1] + self.lag_s - self._clock()
            if rest > 0:
                self._sleep(rest)
            for i, t in self._pending:
                self.snaps[i] = self.client.state(t)
            self._pending = []
        return self.snaps


def to_arrays(snaps: list[dict | None], tilt_cmd_deg: list[float]) -> dict[str, np.ndarray]:
    """Snapshots (None = no answer) -> episode arrays as in the simulation (NaN where not measured)."""
    T = len(snaps)
    robot = np.full((T, 3), np.nan, np.float32)
    cans = np.full((T, 4, 2), np.nan, np.float32)
    head = np.full((T, 2), np.nan, np.float32)
    cip = np.zeros((T, 4), bool)
    valid = np.zeros(T, bool)
    cvalid = np.zeros((T, 4), bool)
    dt = np.full(T, np.nan, np.float32)
    for i, s in enumerate(snaps):
        head[i, 1] = tilt_cmd_deg[i]
        if not s:
            continue
        valid[i] = bool(s.get("gt_valid")) and s.get("robot_xy_yaw") is not None
        if valid[i]:
            robot[i] = s["robot_xy_yaw"]
        if s.get("head_pan_deg") is not None:
            head[i, 0] = s["head_pan_deg"]
        for k, (p, v) in enumerate(zip(s.get("cans_xy") or [None] * 4, s.get("cans_valid") or [False] * 4)):
            if p is not None and v:
                cans[i, k] = p
                cvalid[i, k] = True
        cip[i] = [bool(c) for c in (s.get("can_in_pusher") or [False] * 4)]
        if s.get("dt_ms") is not None:
            dt[i] = s["dt_ms"]
    return {"gt_robot_xy_yaw": robot, "gt_cans_xy": cans, "gt_goals_xy": GOALS_XY.copy(), "gt_head_pan_tilt_deg": head,
            "gt_can_in_pusher": cip, "gt_valid": valid, "gt_cans_valid": cvalid, "gt_dt_ms": dt}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose(robot: np.ndarray, valid: np.ndarray, idx: list[int]) -> list[float] | None:
    for i in idx:
        if valid[i]:
            x, y, yaw = (float(v) for v in robot[i])
            return [round(x, 3), round(y, 3), round(math.degrees(yaw), 1)]
    return None


def summarize(arr: dict[str, np.ndarray], phases: list[str], task: int) -> dict[str, Any]:
    """Episode measures from to_arrays() output; phases per step ('capture' / 'release' / 'home')."""
    robot, valid, cans, cv, cip = (arr[k] for k in ("gt_robot_xy_yaw", "gt_valid", "gt_cans_xy", "gt_cans_valid",
                                                    "gt_can_in_pusher"))
    T = len(valid)
    tc, tg = task // 2, task % 2
    ph = list(phases)
    rel = [i for i in range(T) if ph[i] == "release"]
    home = [i for i in range(T) if ph[i] == "home"]
    out: dict[str, Any] = {"schema": SCHEMA, "steps": T, "valid_share": round(float(valid.mean()), 3) if T else 0.0,
                           "start_pose": _pose(robot, valid, list(range(T))),
                           "end_pose": _pose(robot, valid, list(range(T - 1, -1, -1))),
                           "release_pose": _pose(robot, valid, rel) if rel else None,
                           "home_start_pose": _pose(robot, valid, home) if home else None}
    end = out["end_pose"]
    if home and end is not None:
        gx, gy = GOALS_XY[1 - tg]
        out["home_pos_cm"] = round(100 * math.hypot(end[0], end[1]), 1)
        out["home_yaw_deg"] = round(abs(math.degrees(_wrap(math.atan2(gy, gx) - math.radians(end[2])))), 1)
    moved = {}
    for k in range(4):
        idx = np.flatnonzero(cv[:, k])
        if k != tc and len(idx) >= 2:
            moved[k] = round(100 * float(np.hypot(*(cans[idx[-1], k] - cans[idx[0], k]))), 1)
    out["foreign_moved_cm"] = moved
    out["foreign_moved"] = any(v > 100 * FOREIGN_MOVED_M for v in moved.values())
    touch = 0
    for i in range(1, T):
        if cv[i, tc] and cv[i - 1, tc] and not cip[i, tc] and not cip[i - 1, tc] and ph[i - 1] == "capture":
            touch += float(np.hypot(*(cans[i, tc] - cans[i - 1, tc]))) > TOUCH_M
    out["touch_target_steps"] = int(touch)
    turned, prev = 0.0, None
    for i in range(T):
        if valid[i]:
            if prev is not None:
                turned += abs(_wrap(float(robot[i, 2]) - prev))
            prev = float(robot[i, 2])
    out["turn_rev"] = round(turned / (2 * math.pi), 2)
    cap = [i for i in range(T) if cip[i, tc] and ph[i] == "capture"]
    out["capture_pose"] = _pose(robot, valid, cap) if cap else None
    out["target_in_pusher_steps"] = len(cap)
    return out
