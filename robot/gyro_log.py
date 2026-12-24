"""Writes down the gyro of the robot (MPU6050) during a live run; nothing else uses it yet.

The robot sends a status line about five times a second: "INFO:... | <servos> | G:x,y,z A:x,y,z", or "MPU:N/A" without the
sensor. x, y, z are the raw numbers of the robot software: which axis points up, the sign and the unit still have to be
measured against the overhead camera (some versions of the driver give rad/s, others deg/s)."""

from __future__ import annotations

import re
import threading
import time

import numpy as np

_N = r"(-?\d+(?:\.\d+)?)"
_LINE = re.compile(rf"G:{_N},{_N},{_N} A:{_N},{_N},{_N}")


def parse(line: str) -> tuple[float, ...] | None:
    """(gx, gy, gz, ax, ay, az) of a status line, None if it carries no gyro."""
    m = _LINE.search(line) if line.startswith("INFO:") else None
    return tuple(float(v) for v in m.groups()) if m else None


class GyroLog:
    """Looks at the last status line of the robot client 100 times a second and keeps each new one."""

    def __init__(self, last_status, t0: float, clock=time.monotonic):
        self._last_status, self._t0, self._clock = last_status, t0, clock
        self._old = ""
        self.rows: list[tuple[float, ...]] = []         # seconds since t0 (as timestamp_sec), gyro, acceleration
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
        """-> [n, 7]"""
        self._end.set()
        if self._thread.is_alive():
            self._thread.join(1.0)
        return np.asarray(self.rows, float).reshape(-1, 7)


__all__ = ["GyroLog", "parse"]
