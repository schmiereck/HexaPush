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


def marked_distance(stack) -> float:
    """From the robot's centre to the nearest marked can on its map; inf if there is none."""
    st = stack._now[0]
    at = [st.cans_world_xy[j] for j in stack.order.avoid if st.can_known[j]]
    return min((math.hypot(x - st.pose_xy_yaw[0], y - st.pose_xy_yaw[1]) for x, y in at), default=math.inf)


class TwoNets:
    """Looks like the first net from outside: it is asked with its own values, and what it cannot do stays with the scripts, as today.
    The second one sees obs_v2. bind() gives every CommandStack its own.

    Delivering comes first (Thomas, 2026-12-30): after STUCK_STEPS without progress or MAX_STEPS answers of the second net in one
    command, the first net drives until this command ends, even if that pushes the marked can. One exception: turning round with a can
    brings the robot no nearer to its target, so the second net was often given up long before the marked can mattered (live run of
    2026-12-31, 70 cm away). If the can was farther than again_m then, the second net gets its steps once more when it is that close
    (wiki/20 13.42). again_m belongs to the file of the nets; a file without it never does that."""

    def __init__(self, base, avoid, stack=None, again_m: float = 0.0):
        if avoid.obs_dim != AVOID_DIM:
            raise ValueError(f"the net that drives around has to see obs_v2: {avoid.obs_dim} instead of {AVOID_DIM} values")
        self.base, self.avoid, self.stack, self.again_m = base, avoid, stack, float(again_m)
        self.obs_dim, self.act_dim, self.hidden = base.obs_dim, base.act_dim, base.hidden
        self.steps = self.avoid_steps = self.switches = self.handed_over = 0   # asked, answered by the second net, changes, commands given back
        self._last: bool | None = None
        self.again = 0                                                          # commands taken up once more
        self._order, self._used, self._over = None, 0, False                    # of the running command
        self._far, self._taken, self._from = False, False, 0                    # given back far away, taken up again, no_progress_steps then

    def bind(self, stack) -> TwoNets:
        return TwoNets(self.base, self.avoid, stack, self.again_m)

    def act_greedy(self, obs: np.ndarray, mask: np.ndarray | None = None) -> int:
        s = self.stack
        if s is None:
            raise RuntimeError("two nets need the map of a CommandStack: bind() first")
        if self._order is not s.order:
            self._order, self._used, self._over = s.order, 0, False
            self._far, self._taken, self._from = False, False, 0
        self._from = min(self._from, s.no_progress_steps)
        near = (not self._over or self._far and not self._taken) and marked_close(s)
        if near and self._over:
            near = marked_distance(s) <= self.again_m
            if near:
                self._over, self._taken, self._used, self._from = False, True, 0, s.no_progress_steps
                self.again += 1
        if near and (s.no_progress_steps - self._from >= STUCK_STEPS or self._used >= MAX_STEPS):
            near, self._over, self._far = False, True, marked_distance(s) > self.again_m > 0
            self.handed_over += 1
        self.steps += 1
        self._used += near
        self.avoid_steps += near
        self.switches += self._last is not None and near != self._last
        self._last = near
        return self.avoid.act_greedy(s.rl.obs_v2, mask) if near else self.base.act_greedy(obs, mask)


def join_nets(base: str | Path, avoid: str | Path, out: str | Path, again_m: float = 0.0) -> Path:
    """Two .npz files of push nets -> one: the first as before, the second beside it with AVOID in front of every name."""
    a, b = (np.load(str(p), allow_pickle=False) for p in (base, avoid))
    if int(b["obs_dim"]) != AVOID_DIM:
        raise ValueError(f"{avoid}: the second net has to be an obs_v2 net")
    np.savez(str(out), **{k: a[k] for k in a.files}, **{AVOID + k: b[k] for k in b.files},
             **({AVOID + "again_m": np.float64(again_m)} if again_m else {}))
    return Path(out)


__all__ = ["TwoNets", "marked_close", "marked_distance", "join_nets", "Look", "PATH_M", "BODY_M", "HOLD", "STUCK_STEPS", "MAX_STEPS"]
