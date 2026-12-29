"""What the camera says about the robot's own movement, written down in every --commands run. With a gyro nothing reads it during
the run (ProveNet wiki/20 section 11, step 3c). Without one (--home-e3a vo) its turn feeds the own pose (wiki/20 13.18).

turn:   NetResearch's TurnVO (robot/turn_vo.py), turn since the previous picture in deg. Where the gyro leads, the block is
        told what the gyro booked; without one the commanded turn stands in where the picture says nothing.
still:  mean difference between this fovea and the one three steps ago, moved sideways to where they fit best. Small =
        the robot has not moved (NetResearch 47636a7: below 7.4 near a rail 59 % of the standstills at 5 % false alarms).
        Only with the head at rest. Whether the robot wanted to walk is in action_id and is not looked at here.
"""

from __future__ import annotations

import time

import numpy as np

from robot.turn_vo import TurnVO

PAN_CMD = np.array([-30.0, -15.0, 0.0, 15.0, 30.0])     # commanded -> actual head pan, NetResearch hexa_percept.pan_actual
PAN_ACT = np.array([-18.6, -9.4, 0.0, 7.0, 18.4])
PAN_GAIN_OUT = 0.61
TURN_SD_DEG = {True: 1.5, False: 6.0}   # how far the pose may trust the turn of a step, picture valid or not (51 live runs, NetResearch 795024c)
BACK, SHIFT, ROWS, COLS = 3, 16, slice(16, 32), slice(8, 40)


def pan_actual(c: float) -> float:
    if abs(c) > 30.0:
        return float(np.copysign(np.interp(np.copysign(30.0, c), PAN_CMD, PAN_ACT), c) + PAN_GAIN_OUT * (c - np.copysign(30.0, c)))
    return float(np.interp(c, PAN_CMD, PAN_ACT))


def still(a: np.ndarray, b: np.ndarray) -> float:
    """a, b: fovea [3,48,48] of an earlier and a later step."""
    a, b = (np.asarray(v, np.float32)[:, ROWS, COLS] for v in (a, b))
    n = a.shape[-1]
    return min(float(np.abs(a[..., max(-s, 0):n - max(s, 0)] - b[..., max(s, 0):n - max(-s, 0)]).mean())
               for s in range(-SHIFT, SHIFT + 1))


class PictureWatch:
    def __init__(self, leads: bool = False):
        """leads: no gyro, `angle` and `turn_sd` are what the own pose gets."""
        self.vo, self.leads = TurnVO(), bool(leads)
        self.angle, self.turn_sd = 0.0, TURN_SD_DEG[False]
        self._stood = True                  # nothing turned since the last picture that counts
        self._fov: list[tuple[np.ndarray, float]] = []
        self._gyro = [np.nan, np.nan]       # angle at the last two steps
        self.rows: list[tuple] = []

    def standing(self) -> None:
        """The pose was just given from outside: what the legs turned since the last picture is in it already."""
        self.vo.reset()
        self._stood = True

    def step(self, rgb, fovea, pan_deg: float, tilt_deg: float, gyro_deg: float | None, commanded_deg: float = 0.0) -> None:
        """commanded_deg: turn of the action carried out since the last call, by the table; used only if this block leads."""
        t0 = time.perf_counter()
        g = np.nan if gyro_deg is None else float(gyro_deg)
        prior, applied = g - self._gyro[1], self._gyro[1] - self._gyro[0]
        self._gyro = [self._gyro[1], g]
        if self.leads:
            prior, applied = 0.0 if self._stood else float(commanded_deg), None
            fallback, self._stood = prior, False
        turn, votes, valid, back, raw = np.nan, 0, False, 0, np.nan
        try:                                # a measurement must never end a live run
            r = self.vo.step(np.ascontiguousarray(rgb), pan_actual(pan_deg), tilt_deg, prior, applied)
            turn, votes, valid, back, raw = r.delta_yaw_deg, r.n_matches, r.valid, r.back, r.raw_yaw_deg
        except Exception as e:  # noqa: BLE001
            if not any(x[-1] for x in self.rows):
                print(f"[live_fsm] Drehung aus dem Bild: {type(e).__name__}: {e} (Lauf geht weiter)", flush=True)
            self.vo.reset()
            err = True
        else:
            err = False
        if self.leads:
            self.angle += float(turn) if valid else fallback
            self.turn_sd = TURN_SD_DEG[bool(valid)]
        self._fov = (self._fov + [(np.array(fovea), float(pan_deg))])[-BACK - 1:]
        rest = len(self._fov) == BACK + 1 and np.ptp([p for _, p in self._fov]) <= 0.1
        s = still(self._fov[0][0], self._fov[-1][0]) if rest else np.nan
        self.rows.append((turn, votes, valid, back, raw, s, 1000 * (time.perf_counter() - t0), err))

    def arrays(self, n: int) -> dict[str, np.ndarray]:
        c = list(zip(*self.rows[:n])) or [()] * 8
        return dict(cmd_watch_turn_deg=np.asarray(c[0], np.float32), cmd_watch_turn_votes=np.asarray(c[1], np.int16),
                    cmd_watch_turn_valid=np.asarray(c[2], bool), cmd_watch_turn_back=np.asarray(c[3], np.int8),
                    cmd_watch_turn_raw_deg=np.asarray(c[4], np.float32), cmd_watch_still=np.asarray(c[5], np.float32),
                    cmd_watch_ms=np.asarray(c[6], np.float32), cmd_watch_error=np.asarray(c[7], bool))
