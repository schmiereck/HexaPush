"""Where to look next for a can that is nowhere to be seen (ProveNet wiki/20 14.8). Own map and geometry only, no net, no overhead camera.

A can may stand in the shadow of another one. next_place() takes the nearest place on the table from which most of the spots can be seen that
were hidden behind known cans from everywhere the robot has looked around so far."""

from __future__ import annotations

import math

import numpy as np

from robot.language.geometry import CAN_R, TABLE_X, TABLE_Y

CELL_M, GRID_M = 0.05, 0.06
ROOM_RAIL_M, ROOM_CAN_M = 0.22, 0.20        # the robot turns on the spot there: this far from rails and from the middle of known cans
GOOD_SHARE = 0.8                            # as good as the best place: then the nearer one


def _grid(x: float, y: float, step: float) -> np.ndarray:
    a, b = (np.linspace(-v, v, 2 * int(v / step) + 1) for v in (x, y))
    return np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)


def hidden(cells: np.ndarray, eye, cans: np.ndarray) -> np.ndarray:
    """[n] is a can standing there behind one of the cans, seen from eye? The same rule as in the simulator (sim/percept_noise.visible)."""
    out = np.zeros(len(cells), bool)
    d = cells - np.asarray(eye, float)
    r, b = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    for c in cans:
        v = c - np.asarray(eye, float)
        q = math.hypot(*v)
        if q > 1e-6:
            out |= (r > q) & (np.abs(np.angle(np.exp(1j * (b - math.atan2(v[1], v[0]))))) < math.atan2(CAN_R, q))
    return out


def next_place(me, looked, cans, spot=None) -> tuple[float, float] | None:
    """me: the robot; looked: where it has looked around; cans: the known ones. spot: where the map has
    the can nevertheless; if that is hidden from here, only this spot counts. None: nothing was hidden, or no place shows more."""
    cans = np.asarray(cans, float).reshape(-1, 2)
    if not len(cans):
        return None
    cells = _grid(TABLE_X - CAN_R, TABLE_Y - CAN_R, CELL_M)
    cells = cells[(np.hypot(*(cells[:, None] - cans[None]).transpose(2, 0, 1)) > 2 * CAN_R).all(1)]
    if spot is not None and hidden(np.array([spot], float), me, cans)[0]:
        cells = np.array([spot], float)
    else:
        for eye in looked:
            cells = cells[hidden(cells, eye, cans)]
    spots = _grid(TABLE_X - ROOM_RAIL_M, TABLE_Y - ROOM_RAIL_M, GRID_M)
    spots = spots[(np.hypot(*(spots[:, None] - cans[None]).transpose(2, 0, 1)) > ROOM_CAN_M).all(1)]
    if not len(cells) or not len(spots):
        return None
    shown = np.array([np.count_nonzero(~hidden(cells, s, cans)) for s in spots])
    if shown.max() == 0:
        return None
    spots = spots[shown >= GOOD_SHARE * shown.max()]
    x, y = spots[int(np.argmin(np.hypot(*(spots - np.asarray(me, float)).T)))]
    return float(x), float(y)


__all__ = ["next_place", "hidden"]
