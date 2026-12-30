"""Two push nets and the rule that chooses between them (ProveNet wiki/20 13.23, decided by the architect).

Is a can that is to be avoided close to the way or to the robot, the net that learned to drive around drives, everywhere else the
other one, exactly as it would alone. The rule looks at the robot's own map only; a net drives in every step, never a script.
The training asks the planner by the same rule (sim/avoid_teacher.py), so there is one rule and not two.

Both nets are in one file (join_nets), load_rl_checkpoint returns them as TwoNets, CommandStack binds them to itself.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PATH_M, BODY_M = 0.21, 0.25         # marked can this close to the straight way, or to the robot's centre (99 % of the steps where it matters)
HOLD = 0.125                        # a held can rides this far in front of the robot's centre
AVOID = "avoid__"                   # in the file: in front of the names of the weights of the second net


class Look:
    """What the robot knows in this frame."""

    def __init__(self, stack):
        o, (st, cs) = stack.order, stack._now
        self.order, self.tc = o, stack.rl.tc
        self.pose = tuple(float(v) for v in st.pose_xy_yaw)
        self.cans = np.array(st.cans_world_xy, float)
        self.known = np.array(st.can_known, bool) & np.isfinite(self.cans).all(1)
        self.pix = bool(cs.pixel_target_in_pusher)
        self.c, self.s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.rel = None
        if self.known[self.tc]:
            dx, dy = self.cans[self.tc] - self.pose[:2]
            self.rel = self.c * dx + self.s * dy, -self.s * dx + self.c * dy
        mouth = self.rel is not None and abs(self.rel[1]) < 0.05 and 0.08 < self.rel[0] < 0.185
        self.held = o.action == "TRANSPORT" and (self.pix or mouth)
        self.answer = bool(st.pose_valid) and (self.held or self.rel is not None)
        if self.held:
            self.cans[self.tc], self.known[self.tc] = np.add(self.pose[:2], (HOLD * self.c, HOLD * self.s)), True


def marked_close(stack, path_m: float = PATH_M, body_m: float = BODY_M) -> bool:
    """Does a marked can the robot knows of lie close to the straight way ahead or to the robot?"""
    if stack.order is None or stack.order.action not in ("GRAB", "TRANSPORT") or not stack.order.avoid:
        return False
    k = Look(stack)
    if not k.answer:
        return False
    a, b = (k.cans[k.tc], np.array(stack._target_now(stack._now[0]), float)) if k.held else (np.array(k.pose[:2]), k.cans[k.tc])
    for j in k.order.avoid:
        if j != k.tc and k.known[j]:
            m, u = k.cans[j], b - a
            f = min(1.0, max(0.0, float((m - a) @ u) / max(1e-9, float(u @ u))))
            if math.hypot(*(m - a - f * u)) <= path_m or math.hypot(*(m - k.pose[:2])) <= body_m:
                return True
    return False


class TwoNets:
    """Looks like one push net from outside. bind() gives every CommandStack its own."""

    def __init__(self, base, avoid, stack=None):
        if base.obs_dim != avoid.obs_dim:
            raise ValueError(f"both nets have to see the same: {base.obs_dim} and {avoid.obs_dim} values")
        self.base, self.avoid, self.stack = base, avoid, stack
        self.obs_dim, self.act_dim, self.hidden = base.obs_dim, base.act_dim, base.hidden
        self.steps = self.avoid_steps = self.switches = 0      # asked, answered by the second net, changes between the two
        self._last: bool | None = None

    def bind(self, stack) -> TwoNets:
        return TwoNets(self.base, self.avoid, stack)

    def act_greedy(self, obs: np.ndarray, mask: np.ndarray | None = None) -> int:
        if self.stack is None:
            raise RuntimeError("two nets need the map of a CommandStack: bind() first")
        near = marked_close(self.stack)
        self.steps += 1
        self.avoid_steps += near
        self.switches += self._last is not None and near != self._last
        self._last = near
        return (self.avoid if near else self.base).act_greedy(obs, mask)


def join_nets(base: str | Path, avoid: str | Path, out: str | Path) -> Path:
    """Two .npz files of push nets -> one: the first as before, the weights of the second beside it."""
    a, b = (np.load(str(p), allow_pickle=False) for p in (base, avoid))
    head = [k for k in a.files if not k.startswith("sd__")]
    if any(str(a[k]) != str(b[k]) for k in head):
        raise ValueError("the two nets are not built alike")
    np.savez(str(out), **{k: a[k] for k in a.files}, **{AVOID + k: b[k] for k in b.files if k.startswith("sd__")})
    return Path(out)


__all__ = ["TwoNets", "marked_close", "join_nets", "Look", "PATH_M", "BODY_M", "HOLD"]
