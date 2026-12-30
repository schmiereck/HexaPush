"""Two push nets and the rule that chooses between them (ProveNet wiki/20 13.23, decided by the architect).

Is a can that is to be avoided close to the way or to the robot, the net that learned to drive around drives, everywhere else the
other one, exactly as it would alone. If driving around takes too long, the other one finishes the command (13.25). The rule looks at the robot's own map only; a net drives in every step, never a script.
The training asks the planner by the same rule (sim/avoid_teacher.py), so there is one rule and not two.

Both nets are in one file (join_nets), load_rl_checkpoint returns them as TwoNets, CommandStack binds them to itself.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PATH_M, BODY_M = 0.21, 0.25         # marked can this close to the straight way, or to the robot's centre (99 % of the steps where it matters)
HOLD = 0.125                        # a held can rides this far in front of the robot's centre
STUCK_STEPS, MAX_STEPS = 10, 40     # when the first net takes over again; chosen by NetResearch on its set H, judged on E and F (LOGBUCH 2026-12-30)
AVOID, AVOID_DIM = "avoid__", 46    # in the file: in front of all names of the second net; it is an obs_v2 net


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
    """Looks like the first net from outside: it is asked with its own values, and what it cannot do stays with the scripts, as today.
    The second one sees obs_v2. bind() gives every CommandStack its own.

    Delivering comes first (Thomas, 2026-12-30): after STUCK_STEPS without progress or MAX_STEPS answers of the second net in one
    command, the first net drives until this command ends, even if that pushes the marked can."""

    def __init__(self, base, avoid, stack=None):
        if avoid.obs_dim != AVOID_DIM:
            raise ValueError(f"the net that drives around has to see obs_v2: {avoid.obs_dim} instead of {AVOID_DIM} values")
        self.base, self.avoid, self.stack = base, avoid, stack
        self.obs_dim, self.act_dim, self.hidden = base.obs_dim, base.act_dim, base.hidden
        self.steps = self.avoid_steps = self.switches = self.handed_over = 0   # asked, answered by the second net, changes, commands given back
        self._last: bool | None = None
        self._order, self._used, self._over = None, 0, False                    # of the running command

    def bind(self, stack) -> TwoNets:
        return TwoNets(self.base, self.avoid, stack)

    def act_greedy(self, obs: np.ndarray, mask: np.ndarray | None = None) -> int:
        s = self.stack
        if s is None:
            raise RuntimeError("two nets need the map of a CommandStack: bind() first")
        if self._order is not s.order:
            self._order, self._used, self._over = s.order, 0, False
        near = not self._over and marked_close(s)
        if near and (s.no_progress_steps >= STUCK_STEPS or self._used >= MAX_STEPS):
            near, self._over = False, True
            self.handed_over += 1
        self.steps += 1
        self._used += near
        self.avoid_steps += near
        self.switches += self._last is not None and near != self._last
        self._last = near
        return self.avoid.act_greedy(s.rl.obs_v2, mask) if near else self.base.act_greedy(obs, mask)


def join_nets(base: str | Path, avoid: str | Path, out: str | Path) -> Path:
    """Two .npz files of push nets -> one: the first as before, the second beside it with AVOID in front of every name."""
    a, b = (np.load(str(p), allow_pickle=False) for p in (base, avoid))
    if int(b["obs_dim"]) != AVOID_DIM:
        raise ValueError(f"{avoid}: the second net has to be an obs_v2 net")
    np.savez(str(out), **{k: a[k] for k in a.files}, **{AVOID + k: b[k] for k in b.files})
    return Path(out)


__all__ = ["TwoNets", "marked_close", "join_nets", "Look", "PATH_M", "BODY_M", "HOLD", "STUCK_STEPS", "MAX_STEPS"]
