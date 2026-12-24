"""Writes down the gyro of the robot (MPU6050) during a live run; nothing else uses it yet.

The robot sends a status line about five times a second: "INFO:... | <servos> | G:x,y,z A:x,y,z", or "MPU:N/A" without the
sensor. z points up, left is positive (measured against the overhead camera, ProveNet wiki/20). Two versions:
    old robot software: G in rad/s, nothing else (first status lines 12 s after connecting)
    new (Adeept_RaspClaws FT55): G in deg/s, then " Y:<angle>,<robot time>,<zeroed>;" = turn summed up on the robot from
    50 values a second, in deg, not wrapped"""

from __future__ import annotations

import re
import threading
import time

import numpy as np

_N = r"(-?\d+(?:\.\d+)?)"
_LINE = re.compile(rf"G:{_N},{_N},{_N} A:{_N},{_N},{_N}(?: Y:{_N},{_N},([01]);)?")
COLUMNS = ("t", "gx", "gy", "gz", "ax", "ay", "az", "yaw_deg", "robot_t", "zeroed")


def parse(line: str) -> tuple[float, ...] | None:
    """COLUMNS without t, the last three NaN from the old robot software; None if the line carries no gyro."""
    m = _LINE.search(line) if line.startswith("INFO:") else None
    return tuple(float("nan") if v is None else float(v) for v in m.groups()) if m else None


class GyroLog:
    """Looks at the last status line of the robot client 100 times a second and keeps each new one."""

    def __init__(self, last_status, t0: float, clock=time.monotonic):
        self._last_status, self._t0, self._clock = last_status, t0, clock
        self._old = ""
        self.rows: list[tuple[float, ...]] = []         # COLUMNS; t = seconds since t0 (as timestamp_sec)
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "GyroLog":
        self._thread.start()
        return self

    def look(self) -> None:
        line = self._last_status()
        if line != self._old:
            self._old = line
            v = parse(line)
            if v is not None:
                self.rows.append((self._clock() - self._t0, *v))

    def _loop(self) -> None:
        while not self._end.wait(0.01):
            self.look()

    def stop(self) -> np.ndarray:
        """-> [n, 10]"""
        self._end.set()
        if self._thread.is_alive():
            self._thread.join(1.0)
        return np.asarray(self.rows, float).reshape(-1, len(COLUMNS))


__all__ = ["COLUMNS", "GyroLog", "parse"]
