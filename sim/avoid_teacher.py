"""Teacher for driving around a can that is to be avoided. TRAINING ONLY, never on the robot (ProveNet wiki/20 13.20, plan:
NetResearch PLAN_OBSV2_LEHRER.md). It plans the way over the robot's pose (x, y, yaw) on the robot's own map and says for every
drive action how many steps the rest takes, a touched marked can counted as many steps more.

    teacher = AvoidTeacher()                    # one per process; reset() at the start of every episode
    if teacher.asked(stack):                    # a marked can is close to the way or to the robot
        c = teacher.costs(stack, mask)          # float32[7], inf = not possible here; argmin is what the teacher drives

It reads the stack only (map, pose, CaptureState, command), changes nothing in it and draws nothing at random. What the robot does
not know, it does not know either: no answer while the target can is unknown. The last plan is kept only to save time: as long as
the cans stay where they were on the map (REPLAN_M), it is the same plan. Needs torch.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from robot.language.geometry import CAN_R, TABLE_X, TABLE_Y, MeaningError
from robot.language.resolver import Refusal, goal_margin
from robot.language.world import WorldState
from robot.planner.avoid_net import BODY_M, HOLD, PATH_M, Look, marked_close
from robot.planner.contracts import ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, TURN_LEFT, TURN_RIGHT
from robot.planner.rl_push import RL_ACT_DIM

from .hexapush_sim import MOTION_LIVE, MOTION_V7

WIDE_M = 0.06                       # from this distance on being close to a can costs
HIT, NEAR, FOREIGN = 60.0, 6.0, 0.2  # steps: touching a marked can, just not touching it, share of both for the other cans
TURN_HELD = 4.0                     # turning on the spot loses the held can more easily than an arc
LEAD = 3.0                          # where a rule and not the plan decides, its action is this many steps ahead
REPLAN_M = 0.03
FAR = 400.0
FREE, HELD = (1, 2, 3, 4, 5, 6), (1, 3, 4, 5, 6)

DX, N_YAW = 0.025, 36
_GX, _GY = np.arange(-0.65, 0.6501, DX), np.arange(-0.30, 0.3001, DX)
_X, _Y, _A = np.meshgrid(_GX, _GY, np.arange(N_YAW) * 2 * math.pi / N_YAW, indexing="ij")
_C, _S = np.cos(_A), np.sin(_A)
_MX, _MY = np.arange(-0.72, 0.7201, 0.02), np.arange(-0.37, 0.3701, 0.02)      # where the held can may be put
_MOVE = {a: MOTION_LIVE.get(a, MOTION_V7[a]) for a in FREE}
_TABLES: dict = {}


def _after(p, a: int) -> tuple[float, float, float]:
    dx, dy, dyaw = _MOVE[a]
    c, s = math.cos(p[2]), math.sin(p[2])
    return p[0] + c * dx - s * dy, p[1] + s * dx + c * dy, p[2] + math.radians(dyaw)


def _table(acts: tuple):
    """Where every action leads from every place of the grid, as one sparse matrix, and what leaving the grid costs."""
    if acts not in _TABLES:
        import torch
        torch.set_num_threads(1)
        idx, weight, out = [], [], []
        for a in acts:
            dx, dy, dyaw = _MOVE[a]
            x, y = (_X + _C * dx - _S * dy - _GX[0]) / DX, (_Y + _S * dx + _C * dy - _GY[0]) / DX
            t = (_A + math.radians(dyaw)) / (2 * math.pi) * N_YAW
            gone = ((x < 0) | (x > len(_GX) - 1) | (y < 0) | (y > len(_GY) - 1)).ravel()
            x, y = np.clip(x, 0, len(_GX) - 1.001), np.clip(y, 0, len(_GY) - 1.001)
            i, j, k = (np.floor(v).astype(int) for v in (x, y, t))
            u, v, w = x - i, y - j, t - k
            for q in range(8):
                a1, b1, c1 = q >> 2, (q >> 1) & 1, q & 1
                idx.append((((i + a1) * len(_GY) + j + b1) * N_YAW + (k + c1) % N_YAW).ravel())
                weight.append(((u if a1 else 1 - u) * (v if b1 else 1 - v) * (w if c1 else 1 - w)).ravel() * ~gone)
            out.append(FAR * gone)
        n, k = _X.size, len(acts)
        order = lambda parts: np.concatenate([np.stack(parts[8 * m:8 * m + 8], 1).ravel() for m in range(k)])
        _TABLES[acts] = (torch.sparse_csr_tensor(torch.arange(0, 8 * n * k + 1, 8), torch.from_numpy(order(idx)),
                                                 torch.from_numpy(order(weight).astype(np.float32)), size=(k * n, n)),
                         torch.from_numpy(np.concatenate(out).astype(np.float32)))
    return _TABLES[acts]


def _field(cost: np.ndarray, goal: np.ndarray, acts: tuple, start: np.ndarray | None = None) -> np.ndarray:
    """Steps to the goal from every place, at most FAR. start: an older plan to begin with, the end is the same."""
    import torch
    m, out = _table(acts)
    g, c = torch.from_numpy(goal.ravel().copy()), torch.from_numpy((1 + cost).ravel().astype(np.float32))
    v = torch.full((_X.size,), FAR) if start is None else torch.from_numpy(start.ravel().copy())
    v[g] = 0
    for i in range(400):
        new = (c + (m @ v + out).view(len(acts), -1).min(0).values).clamp(max=FAR)
        new[g] = 0
        end = i % 4 == 3 and float((new - v).abs().max()) < 0.4
        v = new
        if end:
            break
    return v.numpy().reshape(_X.shape)


def _value(v: np.ndarray, p) -> float:
    x = (min(max(p[0], _GX[0]), _GX[-1] - 1e-6) - _GX[0]) / DX
    y = (min(max(p[1], _GY[0]), _GY[-1] - 1e-6) - _GY[0]) / DX
    t = (p[2] % (2 * math.pi)) / (2 * math.pi) * N_YAW
    i, j, k = int(x), int(y), int(t)
    cell = v[np.ix_([i, min(i + 1, len(_GX) - 1)], [j, min(j + 1, len(_GY) - 1)], [k % N_YAW, (k + 1) % N_YAW])]
    return float(np.einsum("abc,a,b,c", cell, [1 - x + i, x - i], [1 - y + j, y - j], [1 - t + k, t - k]))


def _box(x, y, x0, x1, half):
    return np.hypot(x - np.clip(x, x0, x1), y - np.clip(y, -half, half))


def _seen(can):
    """The can as seen from every place of the grid."""
    dx, dy = can[0] - _X, can[1] - _Y
    return _C * dx + _S * dy, -_S * dx + _C * dy


def _gap(x, y, held: bool):
    """Free space between this can and body, wires and the held can."""
    d = np.minimum(_box(x, y, -0.085, 0.085, 0.11), _box(x, y, 0.085, 0.175, 0.05))
    if held:
        d = np.minimum(d, np.hypot(x - HOLD, y) - CAN_R)
    return d - CAN_R


class AvoidTeacher:
    def __init__(self, path_m: float = PATH_M, body_m: float = BODY_M, wide_m: float = WIDE_M, replan_m: float = REPLAN_M,
                 foreign: float = FOREIGN, every: bool = False):
        """foreign: share of HIT and NEAR for cans without a mark. every: asked() also when such a can is close (step 6.2)."""
        self.foreign, self.every = float(foreign), bool(every)
        self.path_m, self.body_m, self.wide_m, self.replan_m = float(path_m), float(body_m), float(wide_m), float(replan_m)
        self.reset()

    def reset(self) -> None:
        self._plan = None               # (order, held, known, cans, field, margins, things)
        self.things = np.zeros((0, 3))
        self.plans = 0

    def asked(self, stack, things=()) -> bool:
        """Does a marked can the robot knows of lie so close that the teacher and not the old net should answer? things: (x, y, radius, ..)
        without a name, on the robot's map; only with every."""
        if self.every and stack.order is not None:
            o = stack.order
            st, more = stack._now[0], np.array([t[:2] for t in things], float).reshape(-1, 2)
            now = SimpleNamespace(pose_xy_yaw=st.pose_xy_yaw, pose_valid=st.pose_valid, cans_world_xy=np.vstack([st.cans_world_xy, more]),
                                  can_known=np.append(st.can_known, np.ones(len(more), bool)))
            stack = SimpleNamespace(order=SimpleNamespace(action=o.action, avoid=tuple(k for k in range(4 + len(more)) if k != stack.rl.tc)),
                                    rl=stack.rl, _now=(now, stack._now[1]), _target_now=lambda _, real=stack: real._target_now(st))
        return marked_close(stack, self.path_m, self.body_m)

    def costs(self, stack, mask=None, things=()) -> np.ndarray:
        out = np.full(RL_ACT_DIM, np.inf, np.float32)
        if stack.order is None or stack.order.action not in ("GRAB", "TRANSPORT"):
            return out
        k = Look(stack)
        self.things = np.array([t[:3] for t in things], float).reshape(-1, 3)
        acts = [a for a in (HELD if k.held else FREE) if mask is None or mask[a]]
        if not k.answer or not acts:
            return out
        field, margins, cans0 = self._planned(k, stack)
        # The map jumps with every sighting. Before the grab it counts where the robot stands to the target can, not to the table.
        p = k.pose if k.held else (*(np.array(k.pose[:2]) + cans0[k.tc] - k.cans[k.tc]), k.pose[2])
        v = {}
        for a in acts:
            q = _after(p, a)
            v[a] = _value(field, q) + (3.0 if abs(q[0]) > 0.65 or abs(q[1]) > 0.30 else 0.0) \
                + (TURN_HELD if k.held and a in (TURN_LEFT, TURN_RIGHT) else 0.0)
        best, there, on = min(v.values()), _value(field, p) < 0.5, None
        if k.held and not k.pix and k.rel is not None and k.rel[0] > 0.13:
            on = 15.0                                           # stands at the tips of the wires: first walk on
        elif k.held and there:                                  # there by its own map, but not DONE yet: deeper into the target
            v = {a: 100.0 * (margins.max() - self._margin(margins, _after(p, a))) for a in acts}
        elif not k.held and 0.10 < k.rel[0] < 0.30 and abs(k.rel[1]) < 0.03:
            on = 12.0                                           # straight in front: take it
        elif not k.held and there and k.rel[0] < 0.2:
            on = math.inf
        if on is not None and FORWARD in v and v[FORWARD] < best + on:
            v[FORWARD] = min(v[FORWARD], best - LEAD)
        for a, c in v.items():
            out[a] = c
        return out

    @staticmethod
    def _margin(margins: np.ndarray, p) -> float:
        i = round((p[0] + HOLD * math.cos(p[2]) - _MX[0]) / 0.02)
        j = round((p[1] + HOLD * math.sin(p[2]) - _MY[0]) / 0.02)
        return float(margins[min(max(i, 0), len(_MX) - 1), min(max(j, 0), len(_MY) - 1)])

    def _planned(self, k: Look, stack):
        old, start = self._plan, None
        if old is not None and old[0] is k.order and old[1] == k.held:
            a, b = (k.cans, old[3]) if k.held else (k.cans - k.cans[k.tc], old[3] - old[3][k.tc])
            moved = max((math.hypot(*(a[j] - b[j])) for j in range(4) if j != k.tc and k.known[j] and old[2][j]), default=0.0)
            shift = 0.0 if k.held else math.hypot(*(k.cans[k.tc] - old[3][k.tc]))
            if (old[2] == k.known).all() and moved <= self.replan_m and shift <= 2 * self.replan_m and self._same_things(k, old):
                return old[4], old[5], old[3]
            start = old[4]
        cost, goal, margins = self._terrain(k, stack)
        field = _field(cost, goal, HELD if k.held else FREE, start)
        self._plan = (k.order, k.held, k.known.copy(), k.cans.copy(), field, margins, self._rel(k, self.things, k.cans[k.tc]))
        self.plans += 1
        return field, margins, self._plan[3]

    @staticmethod
    def _rel(k: Look, things: np.ndarray, tc) -> np.ndarray:
        """Like the cans: before the grab it counts where a thing stands to the target can."""
        return things if k.held else things - (*tc, 0.0)

    def _same_things(self, k: Look, old) -> bool:
        a, b = self._rel(k, self.things, k.cans[k.tc]), old[6]
        return len(a) == len(b) and (not len(a) or float(np.abs(a - b).max()) <= self.replan_m)

    def _terrain(self, k: Look, stack):
        cost = np.zeros(_X.shape, np.float32)
        for j in range(4):
            if j != k.tc and k.known[j]:
                d = _gap(*_seen(k.cans[j]), k.held)
                cost += (1.0 if j in k.order.avoid else self.foreign) \
                    * (np.where(d < 0.005, HIT, 0) + NEAR * np.clip((self.wide_m - d) / (self.wide_m - 0.005), 0, 1))
        for x, y, radius in self.things:
            d = _gap(*_seen((x, y)), k.held) - (radius - CAN_R)
            cost += self.foreign * (np.where(d < 0.005, HIT, 0) + NEAR * np.clip((self.wide_m - d) / (self.wide_m - 0.005), 0, 1))
        if not k.held:
            x, y = _seen(k.cans[k.tc])
            cost += np.where((_gap(x, y, False) < 0.004) & ~((np.abs(y) < 0.022) & (x > 0.10)), 40, 0)
            return cost, (np.abs(y) < 0.02) & (x > 0.10) & (x < 0.15), None
        hx, hy = _X + _C * HOLD, _Y + _S * HOLD
        cost += np.where(np.maximum(np.abs(hx) - (TABLE_X - CAN_R), np.abs(hy) - (TABLE_Y - CAN_R)) > 0.005, HIT, 0)
        w = WorldState(k.pose, {j: tuple(k.cans[j]) for j in range(4) if k.known[j]})
        w.carried = k.tc
        try:
            m = np.array([[goal_margin(k.order.goal, (x, y), CAN_R, w) for y in _MY] for x in _MX], float)
        except (Refusal, MeaningError, KeyError):               # a can the target refers to is not on the map
            x, y = stack._target_now(stack._now[0])
            m = k.order.tol_m - np.hypot(_MX[:, None] - x, _MY[None] - y)
        want = min(0.015, 0.6 * m.max()) if m.max() > 0 else m.max() - 1e-6
        i = np.clip(np.round((hx - _MX[0]) / 0.02).astype(int), 0, len(_MX) - 1)
        j = np.clip(np.round((hy - _MY[0]) / 0.02).astype(int), 0, len(_MY) - 1)
        goal = m[i, j] >= want
        free = goal & (cost < HIT / 2)
        return cost, free if free.any() else goal, m
