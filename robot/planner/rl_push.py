"""RL Push-Skill contract (`obs_v1`), lightweight PyTorch policy (`RLPushNet`), and closed-loop stack wrapper
(`RLPushStack`) placing the learned controller directly between `E3a` (`H8all-s1`) and `E0` (`safety_v2.8`).

Architecture (HexaPush STAND.md, ProveNet wiki/19 §5):
  - Replaces `E3b_capture/push + E2 + E1` as one coherent skill over `E0` so no neighboring script interferes.
  - Purely egocentric 36-dim float32 observation `obs_v1` shared identically across `sim/rl_push_env.py` (state RL),
    `tools/export_rl_bc.py` (BC dataset), `bench/sim_obstacle.py` (pixel closed-loop eval), and `robot/live_fsm.py`.
  - 7 locomotion actions (`0..6`: STOP, FWD, BWD, TL, TR, AL, AR). Active head glances (`LOOK_LEFT/RIGHT/HOME`) and
    post-delivery `release -> home` stay cleanly decoupled outside the 7-action RL head.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robot.language.geometry import CAN_R
from sim.safety_detector import apply_safety_shield_v1

from .avoid_net import AVOID, TwoNets
from .contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, LOOK_GOAL_A, LOOK_GOAL_B, LOOK_HOME, LOOK_LEFT,
                        LOOK_PAN_LEFT, LOOK_PAN_RIGHT, LOOK_RIGHT, LOOK_SCAN, STOP, TURN_LEFT, TURN_RIGHT,
                        CaptureState, E3aState, Subgoal, to_body)

OBS_VERSION = "obs_v1"
OBS_V1_DIM = 36
OBS_V2_DIM = 46
OBS_DIMS = {"obs_v1": OBS_V1_DIM, "obs_v2": OBS_V2_DIM}
CIP_SILENT_NORM, TOL_NORM_M, WALL_CLEAR_NORM_M = 20.0, 0.10, 0.15
RL_ACT_DIM = 7  # 0=STOP, 1=FWD, 2=BWD, 3=TL, 4=TR, 5=AL, 6=AR

# Arena half-extents (m), matching sim/hexapush_sim.py (TABLE_X=0.75, TABLE_Y=0.40)
TABLE_X = 0.75
TABLE_Y = 0.40
MAX_AGE_NORM = 60.0
MAX_SINCE_FIX = 40.0

# Compact locomotion encoding (prev_v, prev_w, prev_is_arc) for actions 0..6
_PREV_ACT_ENC: dict[int, tuple[float, float, float]] = {
    STOP: (0.0, 0.0, 0.0),
    FORWARD: (1.0, 0.0, 0.0),
    BACKWARD: (-1.0, 0.0, 0.0),
    TURN_LEFT: (0.0, 1.0, 0.0),
    TURN_RIGHT: (0.0, -1.0, 0.0),
    ARC_LEFT: (1.0, 1.0, 1.0),
    ARC_RIGHT: (1.0, -1.0, 1.0),
}


def ray_wall_dists(pose_xy_yaw: np.ndarray, table_x: float = TABLE_X, table_y: float = TABLE_Y) -> np.ndarray:
    """Egocentric raycast distances (m) from robot pose to the 4 table boundaries along body +x (front), -x (back),
    +y (left), -y (right). Clipped to [0, 1.6] m."""
    x, y, th = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
    c, s = math.cos(th), math.sin(th)
    dirs = ((c, s), (-c, -s), (-s, c), (s, -c))
    out = np.empty(4, np.float32)
    for i, (dx, dy) in enumerate(dirs):
        best = 1.6
        if abs(dx) > 1e-6:
            t = ((table_x if dx > 0 else -table_x) - x) / dx
            if t >= 0.0:
                best = min(best, t)
        if abs(dy) > 1e-6:
            t = ((table_y if dy > 0 else -table_y) - y) / dy
            if t >= 0.0:
                best = min(best, t)
        out[i] = float(np.clip(best, 0.0, 1.6))
    return out


def legal_action_mask(safety_bits: int) -> np.ndarray:
    """Boolean mask [7] of locomotion actions 0..6 that E0 (`apply_safety_shield_v1`) passes through unchanged."""
    sb = int(safety_bits)
    return np.array([apply_safety_shield_v1(a, sb) == a for a in range(RL_ACT_DIM)], dtype=bool)


def build_obs_v1(
    st: E3aState,
    cs: CaptureState,
    tc: int,
    goal_xy: np.ndarray | tuple[float, float],
    prev_action: int = STOP,
) -> np.ndarray:
    """Build the 36-dim purely egocentric `obs_v1` vector from `E3aState` + `CaptureState` + task target.

    Layout (36 float32, scaled to ~[-1, 1]):
      [0:7]   target can in body frame: (dx/1.0, dy/1.0, r/1.5, sin(b), cos(b), known, age_norm)
      [7:12]  target goal in body frame: (dx/1.5, dy/1.5, r/1.8, sin(b), cos(b))
      [12:24] 3 foreign cans sorted by body distance: 3 x (dx/1.0, dy/1.0, known, age_norm)
      [24:28] body-frame wall distances: (front, back, left, right) / 1.0
      [28:33] state & uncertainty: (cip_target, cip_any, sigma_xy/0.3, sigma_yaw_rad/1.0, since_fix/40)
      [33:36] compact previous action: (prev_v, prev_w, prev_is_arc)
    """
    obs = np.zeros(OBS_V1_DIM, np.float32)
    pose = np.asarray(st.pose_xy_yaw, float).reshape(3)
    rel_all = st.cans_body()  # (4, 2)
    known = np.asarray(st.can_known, bool).reshape(4)
    age = np.asarray(st.can_age_steps, float).reshape(4)

    # [0:7] Target can
    if known[tc] and np.isfinite(rel_all[tc]).all():
        tx, ty = float(rel_all[tc, 0]), float(rel_all[tc, 1])
        tr = math.hypot(tx, ty)
        tb = math.atan2(ty, tx)
        obs[0] = np.clip(tx, -1.6, 1.6)
        obs[1] = np.clip(ty, -1.6, 1.6)
        obs[2] = np.clip(tr / 1.5, 0.0, 1.5)
        obs[3] = math.sin(tb)
        obs[4] = math.cos(tb)
        obs[5] = 1.0
        obs[6] = np.clip(age[tc] / MAX_AGE_NORM, 0.0, 1.0)
    else:
        obs[5] = 0.0
        obs[6] = 1.0

    # [7:12] Target goal
    g_rel = to_body(pose, np.asarray(goal_xy, float).reshape(2))
    gx, gy = float(g_rel[0]), float(g_rel[1])
    gr = math.hypot(gx, gy)
    gb = math.atan2(gy, gx)
    obs[7] = np.clip(gx / 1.5, -1.5, 1.5)
    obs[8] = np.clip(gy / 1.5, -1.5, 1.5)
    obs[9] = np.clip(gr / 1.8, 0.0, 1.5)
    obs[10] = math.sin(gb)
    obs[11] = math.cos(gb)

    # [12:24] 3 foreign cans sorted by body distance (unknown cans go last)
    foreign = []
    for k in range(4):
        if k == tc:
            continue
        if known[k] and np.isfinite(rel_all[k]).all():
            fx, fy = float(rel_all[k, 0]), float(rel_all[k, 1])
            foreign.append((math.hypot(fx, fy), fx, fy, 1.0, float(np.clip(age[k] / MAX_AGE_NORM, 0.0, 1.0))))
        else:
            foreign.append((9.9, 0.0, 0.0, 0.0, 1.0))
    foreign.sort(key=lambda t: t[0])
    for i, (_, fx, fy, fk, fa) in enumerate(foreign[:3]):
        base = 12 + 4 * i
        obs[base] = np.clip(fx, -1.6, 1.6)
        obs[base + 1] = np.clip(fy, -1.6, 1.6)
        obs[base + 2] = fk
        obs[base + 3] = fa

    # [24:28] Egocentric wall distances
    obs[24:28] = ray_wall_dists(pose) if st.pose_valid else np.array([0.5, 0.5, 0.4, 0.4], np.float32)

    # [28:33] Capture state & E3a uncertainty
    obs[28] = 1.0 if cs.pixel_target_in_pusher else 0.0
    obs[29] = 1.0 if cs.pixel_any_in_pusher else 0.0
    obs[30] = float(np.clip(st.sigma_pos / 0.30, 0.0, 2.0))
    obs[31] = float(np.clip(math.radians(st.sigma_yaw_deg), 0.0, 2.0))
    obs[32] = float(np.clip(float(st.steps_since_goal_fix) / MAX_SINCE_FIX, 0.0, 2.0))

    # [33:36] Compact previous locomotion action
    pv, pw, pa = _PREV_ACT_ENC.get(int(prev_action), (0.0, 0.0, 0.0))
    obs[33], obs[34], obs[35] = pv, pw, pa
    return obs


def build_obs_v2(
    st: E3aState,
    cs: CaptureState,
    tc: int,
    target_xy: tuple[float, float] | None,
    prev_action: int = STOP,
    *,
    is_transport: bool,
    tol_m: float,
    avoid: tuple[int, ...] = (),
    cip_silent_steps: int = 0,
) -> np.ndarray:
    """`obs_v2` (contract: ProveNet wiki/20 section 12.7): 46 values, the first 36 are `obs_v1`, so a trained `obs_v1` net goes
    on with weight 0 on the new ones (widen_v1_to_v2). Everything comes from the noisy map, never from the truth.

      [7:12]  target of the can instead of the goal; 0 without a target (GRAB that does not say where the can goes next)
      [36]    has_target
      [37]    1 = TRANSPORT, 0 = GRAB
      [38]    tol_m / 0.10
      [39:42] the foreign can in slot 0..2 of [12:24] is to be avoided
      [42:45] target can: gap between its centre and the nearest rail / 0.15 (1 = can unknown), sin and cos of the direction
              to that rail in the body frame (0, 0 = unknown)
      [45]    steps since the pusher last reported the can / 20, head turned aside does not count
    """
    obs = np.zeros(OBS_V2_DIM, np.float32)
    obs[:OBS_V1_DIM] = build_obs_v1(st, cs, tc, (0.0, 0.0) if target_xy is None else target_xy, prev_action)
    if target_xy is None:
        obs[7:12] = 0.0
    else:
        obs[36] = 1.0
    obs[37] = float(is_transport)
    obs[38] = np.clip(tol_m / TOL_NORM_M, 0.0, 2.0)

    known, rel = np.asarray(st.can_known, bool).reshape(4), st.cans_body()
    there = [k for k in range(4) if known[k] and np.isfinite(rel[k]).all()]
    foreign = sorted((k for k in there if k != tc), key=lambda k: math.hypot(*rel[k]))      # same order as [12:24]
    for i, k in enumerate(foreign):
        obs[39 + i] = float(k in avoid)

    obs[42] = 1.0
    if tc in there:
        x, y = (float(v) for v in st.cans_world_xy[tc])
        gap, way = min((TABLE_X - x, 0.0), (TABLE_X + x, math.pi), (TABLE_Y - y, math.pi / 2), (TABLE_Y + y, -math.pi / 2))
        way -= float(st.pose_xy_yaw[2])
        obs[42:45] = np.clip(gap / WALL_CLEAR_NORM_M, 0.0, 1.5), math.sin(way), math.cos(way)
    obs[45] = np.clip(cip_silent_steps / CIP_SILENT_NORM, 0.0, 1.0)
    return obs


THING_MIN_M = 0.05          # a large thing is moved this close at most


def put_things(obs: np.ndarray, st: E3aState, tc: int, avoid: tuple[int, ...], things) -> np.ndarray:
    """obs_v2 with the three NEAREST THINGS in the places of the three other cans: cans as before, and things the robot has no name
    for, without a mark (ProveNet wiki/20 14.7). things: (x, y, radius, steps since seen) on the map. What is larger than a can is moved
    closer by the difference, so that its edge is where a can's edge would be. Not used by robot_v5."""
    if not len(things):
        return obs
    rel, known = st.cans_body(), np.asarray(st.can_known, bool).reshape(4)
    rows = [(math.hypot(*rel[k]), float(rel[k][0]), float(rel[k][1]), float(st.can_age_steps[k]), float(k in avoid))
            for k in range(4) if k != tc and known[k] and np.isfinite(rel[k]).all()]
    for x, y, radius, age in things:
        p = to_body(np.asarray(st.pose_xy_yaw, float).reshape(3), np.array([x, y], float))
        far = math.hypot(*p)
        near = max(min(far, THING_MIN_M), far - max(0.0, radius - CAN_R))
        rows.append((near, *(float(v) * near / max(far, 1e-6) for v in p), float(age), 0.0))
    out = obs.copy()
    out[12:24], out[39:42] = np.tile((0.0, 0.0, 0.0, 1.0), 3), 0.0
    for i, (_, x, y, age, marked) in enumerate(sorted(rows)[:3]):
        out[12 + 4 * i:16 + 4 * i] = np.clip(x, -1.6, 1.6), np.clip(y, -1.6, 1.6), 1.0, np.clip(age / MAX_AGE_NORM, 0.0, 1.0)
        out[39 + i] = marked
    return out


def widen_v1_to_v2(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Weights of an `obs_v1` net for `obs_v2`: same answer whatever the new values say, until training changes that."""
    w = np.asarray(weights["body.0.weight"], np.float32)
    assert w.shape[1] == OBS_V1_DIM, w.shape
    return {**weights, "body.0.weight": np.hstack([w, np.zeros((len(w), OBS_V2_DIM - OBS_V1_DIM), np.float32)])}


def make_rl_push_net(obs_dim: int = OBS_V1_DIM, act_dim: int = RL_ACT_DIM, hidden: int = 128):
    """Instantiate a compact PyTorch actor-critic MLP (`obs_dim -> hidden -> hidden -> act_dim` + value)."""
    import torch
    import torch.nn as nn

    class RLPushNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.act_dim = int(act_dim)
            self.hidden = int(hidden)
            self.body = nn.Sequential(
                nn.Linear(self.obs_dim, self.hidden),
                nn.Tanh(),
                nn.Linear(self.hidden, self.hidden),
                nn.Tanh(),
            )
            self.policy = nn.Linear(self.hidden, self.act_dim)
            self.value = nn.Linear(self.hidden, 1)

        def forward(self, x: torch.Tensor):
            h = self.body(x)
            return self.policy(h), self.value(h).squeeze(-1)

        @torch.no_grad()
        def act_greedy(self, obs: np.ndarray, mask: np.ndarray | None = None) -> int:
            t = torch.from_numpy(np.asarray(obs, np.float32)).unsqueeze(0)
            logits, _ = self.forward(t)
            logits = logits[0]
            if mask is not None:
                m = torch.from_numpy(np.asarray(mask, bool))
                if m.any():
                    logits = logits.masked_fill(~m, -1e9)
            return int(torch.argmax(logits).item())

    return RLPushNet()


class NumpyRLPushNet:
    """Pure-NumPy inference replica of `RLPushNet` (bit-equivalent to PyTorch, zero torch dependency for live_fsm)."""

    def __init__(self, weights: dict[str, np.ndarray], obs_dim: int = OBS_V1_DIM, act_dim: int = RL_ACT_DIM,
                 hidden: int = 128):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.w0 = np.asarray(weights["body.0.weight"], np.float32)
        self.b0 = np.asarray(weights["body.0.bias"], np.float32)
        self.w1 = np.asarray(weights["body.2.weight"], np.float32)
        self.b1 = np.asarray(weights["body.2.bias"], np.float32)
        self.wp = np.asarray(weights["policy.weight"], np.float32)
        self.bp = np.asarray(weights["policy.bias"], np.float32)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32)
        h = np.tanh(x @ self.w0.T + self.b0)
        h = np.tanh(h @ self.w1.T + self.b1)
        return h @ self.wp.T + self.bp

    def act_greedy(self, obs: np.ndarray, mask: np.ndarray | None = None) -> int:
        logits = self.logits(obs).copy()
        if mask is not None:
            m = np.asarray(mask, bool)
            if m.any():
                logits[~m] = -1e9
        return int(np.argmax(logits))


def export_rl_npz(pt_path: str | Path, npz_path: str | Path | None = None) -> Path:
    """Convert a PyTorch `.pt` RL checkpoint into a pure-NumPy `.npz` checkpoint (no torch needed at runtime)."""
    import torch
    pt_path = Path(pt_path)
    out = Path(npz_path) if npz_path is not None else pt_path.with_suffix(".npz")
    ck = torch.load(str(pt_path), map_location="cpu")
    assert ck.get("obs_version", OBS_VERSION) in OBS_DIMS, f"unknown {ck.get('obs_version')}"
    arrs = {
        "obs_version": np.array(str(ck.get("obs_version", OBS_VERSION))),
        "obs_dim": np.array(int(ck.get("obs_dim", OBS_V1_DIM))),
        "act_dim": np.array(int(ck.get("act_dim", RL_ACT_DIM))),
        "hidden": np.array(int(ck.get("hidden", 128))),
    }
    for k, v in ck["state_dict"].items():
        arrs[f"sd__{k}"] = v.detach().cpu().numpy().astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out), **arrs)
    return out


def save_rl_checkpoint(net, path: str | Path, extra: dict | None = None) -> None:
    import torch
    payload = {
        "obs_version": next(v for v, n in OBS_DIMS.items() if n == int(net.obs_dim)),
        "obs_dim": int(net.obs_dim),
        "act_dim": int(net.act_dim),
        "hidden": int(net.hidden),
        "state_dict": net.state_dict(),
    }
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def _load_rl_npz(path: Path):
    d = np.load(str(path), allow_pickle=False)
    net, meta = _npz_net({k: d[k] for k in d.files if not k.startswith(AVOID)})
    second = {k[len(AVOID):]: d[k] for k in d.files if k.startswith(AVOID)}
    if second:                                                  # two nets in one file, avoid_net.join_nets
        net = TwoNets(net, _npz_net(second)[0], again_m=float(second.get("again_m", 0.0)))
    return net, {**meta, "nets": 1 + bool(second)}


def _npz_net(d: dict):
    ver = str(d["obs_version"].item()) if "obs_version" in d else OBS_VERSION
    assert ver in OBS_DIMS, f"unknown {ver}"
    obs_dim = int(d["obs_dim"].item()) if "obs_dim" in d else OBS_DIMS[ver]
    assert obs_dim == OBS_DIMS[ver], f"{ver} has {OBS_DIMS[ver]} values, not {obs_dim}"
    act_dim = int(d["act_dim"].item()) if "act_dim" in d else RL_ACT_DIM
    hidden = int(d["hidden"].item()) if "hidden" in d else 128
    weights = {k[4:]: d[k] for k in d if k.startswith("sd__")}
    net = NumpyRLPushNet(weights, obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    return net, {"obs_version": ver, "obs_dim": obs_dim, "act_dim": act_dim, "hidden": hidden, "backend": "numpy"}


def load_rl_checkpoint(path: str | Path):
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return _load_rl_npz(p)
    try:
        import torch
    except ModuleNotFoundError as exc:
        npz_fallback = p.with_suffix(".npz")
        if npz_fallback.exists():
            return _load_rl_npz(npz_fallback)
        raise ModuleNotFoundError(
            f"PyTorch is not installed and no NumPy sidecar found at {npz_fallback}. "
            f"Export once via export_rl_npz('{p}') or pass a .npz checkpoint."
        ) from exc
    ck = torch.load(str(p), map_location="cpu")
    assert ck.get("obs_version", OBS_VERSION) in OBS_DIMS, f"unknown {ck.get('obs_version')}"
    net = make_rl_push_net(ck.get("obs_dim", OBS_V1_DIM), ck.get("act_dim", RL_ACT_DIM), ck.get("hidden", 128))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


class RLPushStack:
    """Drop-in replacement for PlannerStack using `RLPushNet` directly between `E3a` and `E0` during capture/push,
    while delegating only active head glances (`LOOK_*`) and post-delivery `release -> home` cleanly."""

    def __init__(self, net, task: int, pose_filter, fix_pan_max_deg: float | None = 65.0,
                 push_tol_m: float = 0.10, look_head: bool = True, release_steps: int = 3):
        from .e1_veto import Veto
        from .e2_compass import Compass, CompassParams
        from .e3b_experts import ExpertParams, SingleCanToGoal

        self.net = net
        self.task = int(task)
        self.tc, self.tg = self.task // 2, self.task % 2
        self.pf = pose_filter
        self.fix_pan_max_deg = fix_pan_max_deg
        self.push_tol_m = float(push_tol_m)
        self.look_head = bool(look_head)
        # Reuses SingleCanToGoal ONLY for release -> home (after RL delivers) and mid-push head glances
        self.expert = SingleCanToGoal(
            self.task,
            params=ExpertParams(push_look=look_head, look_home_face=False, release_steps=int(release_steps)),
            push_to_goal=True,
        )
        self.e2 = Compass(CompassParams(look_head=look_head))
        self.e1 = Veto()
        self.since_fix = 0
        self.last = None
        self._seen = (None, None)
        self._prev_a = STOP
        self.obs_v2: np.ndarray | None = None       # of this frame, from CommandStack: only it knows the command
        self._delivered = False
        self._push_steps = 0
        self._glance_left = 0
        self._glance_phase = 0
        self._glance_dir = 1
        self._look_cool = 0
        self._look_max = 8
        self._look_cooldown = 18

    def state(self, pan: float, vis=None, pos=None) -> E3aState:
        pf = self.pf
        gb = [None, None]
        if vis is not None:
            for g in range(2):
                if vis[4 + g] > 0.5 and math.hypot(*pos[4 + g]) > 0.3:
                    gb[g] = math.degrees(math.atan2(pos[4 + g][1], pos[4 + g][0]))
        return E3aState(pose_xy_yaw=pf.pose, pose_valid=pf.pose_valid, cov_pose=pf.cov,
                        cans_world_xy=pf.cans_world(), can_known=pf.cans_known(), can_age_steps=pf.can_age.copy(),
                        head_pan_deg=float(pan), goal_bearing_deg=tuple(gb), steps_since_goal_fix=self.since_fix)

    def observe(self, pos, vis, pan: float, tilt: float = 0.0) -> bool:
        if self.fix_pan_max_deg is not None and abs(float(pan)) >= self.fix_pan_max_deg:
            self._seen = (None, None)
            self.since_fix += 1
            return False
        f0 = self.pf.fixes
        self.pf.observe(pos, vis, pan, tilt)
        self.since_fix = 0 if self.pf.fixes > f0 else self.since_fix + 1
        self._seen = (pos, vis)
        return True

    def decide(self, pan: float, cs: CaptureState, safety_bits: int = 0) -> int:
        pos, vis = self._seen
        if cs.pixel_target_in_pusher and hasattr(self.pf, "set_carried"):
            self.pf.set_carried(self.tc)
        st = self.state(pan, vis, pos)
        g = st.goals_world_xy[self.tg]

        # Post-delivery: delegate cleanly to release -> home
        if self._delivered:
            sg = self.expert.step(st, cs)
            a0 = self.e2.step(sg, st)
            a, why = self.e1.filter(a0, sg, st, cs)
            self.last = (sg, a0, a, why)
            return a

        # Delivery detection while carrying (matches SingleCanToGoal / sim.in_goal <= 10.3 cm so RL pushes all the way in)
        # Keep _push_steps intact while head is panned (cip naturally drops to 0 when looking sideways at +-45 deg).
        if cs.pixel_target_in_pusher:
            self._push_steps += 1
            x, y, th = st.pose_xy_yaw
            cx, cy = x + 0.135 * math.cos(th), y + 0.135 * math.sin(th)
            gdist = math.hypot(cx - g[0], cy - g[1])
            sx_goal = -1.0 if self.tg == 0 else 1.0
            facing_goal = sx_goal * math.cos(float(th)) > 0.6
            if gdist < self.push_tol_m or (facing_goal and gdist < 0.18 and abs(cy) < 0.15 and self._push_steps >= 28):
                self._delivered = True
                self._glance_left = 0
                self._glance_phase = 0
                self.expert.phase = "release"
                self.expert.release_left = self.expert.p.release_steps
                sg = self.expert.step(st, cs)
                a0 = self.e2.step(sg, st)
                a, why = self.e1.filter(a0, sg, st, cs)
                self.last = (sg, a0, a, why)
                return a
        elif abs(float(pan)) <= 1.0:
            self._push_steps = 0

        # Active head glance outside RL head (decoupled from SingleCanToGoal._look so cip=0 at +-45 deg pan
        # can NEVER reset a glance without cooldown and trap the robot in a head-panning loop).
        if not st.pose_valid:
            sg = Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="localize")
            self.last = (sg, TURN_LEFT, TURN_LEFT, None)
            return TURN_LEFT
        if self.since_fix == 0 and self._glance_left > 0:
            self._glance_left, self._glance_phase, self._look_cool = 0, 0, 0
        if self.look_head and abs(float(pan)) > 1.0 and self.since_fix == 0:
            sg = Subgoal(to_body(st.pose_xy_yaw, g), maul_freigabe=self.tc, carrying=cs.pixel_target_in_pusher,
                         phase_tag="rl_push")
            self.last = (sg, LOOK_HOME, LOOK_HOME, None)
            return LOOK_HOME
        if self.look_head and self._glance_left == 0 and self._look_cool == 0 and abs(float(pan)) <= 1.0:
            blind_thr = 14 if cs.pixel_target_in_pusher else 24
            if self.since_fix >= blind_thr:
                bs = [math.degrees(math.atan2(gb[1], gb[0]))
                      for gb in (to_body(st.pose_xy_yaw, gg) for gg in st.goals_world_xy)]
                b_near = min(bs, key=abs)
                uncertain = (st.sigma_pos > 0.10 or st.sigma_yaw_deg > 18.0 or self.since_fix >= 24)
                if abs(b_near) <= 70.0 or uncertain:
                    if 12.0 <= abs(b_near) <= 85.0:
                        self._glance_dir = 1 if b_near > 0 else -1
                    else:
                        self._glance_dir = -self._glance_dir
                    self._glance_phase = 1
                    self._glance_left = self._look_max
        if self.look_head and self._glance_left > 0:
            if self._glance_dir * float(pan) >= 40.0:
                if self._glance_phase == 1:
                    self._glance_phase = 2
                    self._glance_dir = -self._glance_dir
                else:
                    self._glance_left, self._glance_phase, self._look_cool = 0, 0, self._look_cooldown
            if self._glance_left > 0:
                self._glance_left -= 1
                if self._glance_left == 0:
                    self._glance_phase, self._look_cool = 0, self._look_cooldown
                lt = LOOK_PAN_LEFT if self._glance_dir > 0 else LOOK_PAN_RIGHT
                look_sg = Subgoal(np.zeros(2), look_target=lt, maul_freigabe=self.tc,
                                  carrying=cs.pixel_target_in_pusher, phase_tag="look")
                a0 = self.e2.step(look_sg, st)
                if a0 in (LOOK_LEFT, LOOK_RIGHT, LOOK_HOME):
                    self.last = (look_sg, a0, a0, None)
                    return a0
                self._glance_left, self._glance_phase, self._look_cool = 0, 0, self._look_cooldown
        if abs(float(pan)) > 1.0:
            sg = Subgoal(to_body(st.pose_xy_yaw, g), maul_freigabe=self.tc, carrying=cs.pixel_target_in_pusher,
                         phase_tag="rl_push")
            self.last = (sg, LOOK_HOME, LOOK_HOME, None)
            return LOOK_HOME

        # RL Push-Skill runs DIRECTLY over E0 (no E3b/E2/E1 script interference!)
        if self._look_cool > 0:
            self._look_cool -= 1
        if getattr(self.net, "obs_dim", OBS_V1_DIM) == OBS_V2_DIM:
            assert self.obs_v2 is not None, "an obs_v2 net needs CommandStack"
            obs = self.obs_v2
        else:
            obs = build_obs_v1(st, cs, self.tc, g, prev_action=self._prev_a)
        mask = legal_action_mask(safety_bits) if safety_bits else None
        a = self.net.act_greedy(obs, mask=mask)
        ph = "rl_push" if cs.pixel_target_in_pusher else "rl_capture"
        sg = Subgoal(to_body(st.pose_xy_yaw, g), maul_freigabe=self.tc, carrying=cs.pixel_target_in_pusher,
                     phase_tag=ph)
        self.expert.phase = "push_goal" if cs.pixel_target_in_pusher else "capture"
        self.last = (sg, a, a, None)
        return a

    def step(self, pos, vis, pan: float, cs: CaptureState, tilt: float = 0.0, safety_bits: int = 0) -> int:
        self.observe(pos, vis, pan, tilt)
        return self.decide(pan, cs, safety_bits=safety_bits)

    def executed(self, a: int, cycles: float = 1.0) -> None:
        if 0 <= int(a) < RL_ACT_DIM:
            self._prev_a = int(a)
        if self._delivered and self.last is not None:
            self.e1.executed(self.last[2], a)
        self.pf.move(a, cycles if a in range(1, 9) else 0.0)


__all__ = [
    "OBS_VERSION", "OBS_V1_DIM", "RL_ACT_DIM", "ray_wall_dists", "legal_action_mask",
    "OBS_V2_DIM", "build_obs_v1", "build_obs_v2", "widen_v1_to_v2", "make_rl_push_net", "NumpyRLPushNet", "export_rl_npz",
    "save_rl_checkpoint", "load_rl_checkpoint", "RLPushStack",
]
