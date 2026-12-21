"""Export Behavioral-Cloning (BC) teacher datasets from the scripted PlannerStack (`9c89abd`) inside `RLPushEnv`.

Produces a compact `.npz` archive matching the `obs_v1` contract (`NetResearch` BC -> PPO warmstart):
  obs        float32[N, 36]  egocentric obs_v1 vectors
  action     uint8[N]        teacher locomotion action in 0..6 (STOP, FWD, BWD, TL, TR, AL, AR)
  legal_mask bool[N, 7]      E0 safety_v2.8 legal mask at each step
  episode_id int32[N]        episode index (0..E-1)
  reward     float32[N]      RLPushEnv contract reward
  done       bool[N]         terminal flag
  delivered  bool[E]         per-episode delivery outcome (allows filtering to successful episodes)

Usage:
    python tools/export_rl_bc.py --out bc_push_v1.npz --episodes 400 --seed 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HEXAPUSH = Path(__file__).resolve().parents[1]
if str(HEXAPUSH) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH))

from robot.planner.contracts import STOP  # noqa: E402
from robot.planner.e1_veto import Veto  # noqa: E402
from robot.planner.e2_compass import Compass  # noqa: E402
from robot.planner.e3b_experts import ExpertParams, SingleCanToGoal  # noqa: E402
from robot.planner.rl_push import RL_ACT_DIM  # noqa: E402
from sim.rl_push_env import E3aNoiseParams, RLPushEnv  # noqa: E402


def collect_bc(
    episodes: int = 200,
    seed: int = 100,
    family: str = "push_cross",
    max_steps: int = 200,
    slip_p: float = 0.7,
    noise: E3aNoiseParams | None = None,
    only_delivered: bool = False,
) -> dict[str, np.ndarray]:
    """Run the scripted E3b+E2+E1 teacher inside `RLPushEnv` and record `(obs_v1, action, legal_mask, ...)`."""
    env = RLPushEnv(family=family, max_steps=max_steps, slip_p=slip_p, noise=noise, split="train")
    obs_all, act_all, mask_all, ep_all, rew_all, done_all = [], [], [], [], [], []
    del_flags = []
    kept = 0
    try:
        for ep in range(int(episodes)):
            obs, info = env.reset(seed=int(seed) + ep * 37)
            ex = SingleCanToGoal(info["task"], params=ExpertParams(push_look=False), push_to_goal=True)
            e2, e1 = Compass(), Veto()
            ep_obs, ep_act, ep_mask, ep_rew, ep_done = [], [], [], [], []
            for _ in range(max_steps):
                st, cs = env.last_state, env.last_capture
                sg = ex.step(st, cs)
                a0 = e2.step(sg, st)
                a, _ = e1.filter(a0, sg, st, cs)
                if not (0 <= a < RL_ACT_DIM):
                    a = STOP
                ep_obs.append(obs.copy())
                ep_act.append(a)
                ep_mask.append(info["legal_mask"].copy())
                obs, r, done, info = env.step(a)
                e1.executed(a, env._prev_a)
                ep_rew.append(r)
                ep_done.append(done)
                if done:
                    break
            ok = bool(info["delivered"])
            if only_delivered and not ok:
                continue
            n = len(ep_act)
            obs_all.append(np.asarray(ep_obs, np.float32))
            act_all.append(np.asarray(ep_act, np.uint8))
            mask_all.append(np.asarray(ep_mask, bool))
            ep_all.append(np.full(n, kept, np.int32))
            rew_all.append(np.asarray(ep_rew, np.float32))
            done_all.append(np.asarray(ep_done, bool))
            del_flags.append(ok)
            kept += 1
    finally:
        env.close()

    if not obs_all:
        return {
            "obs": np.zeros((0, env.obs_dim), np.float32),
            "action": np.zeros((0,), np.uint8),
            "legal_mask": np.zeros((0, RL_ACT_DIM), bool),
            "episode_id": np.zeros((0,), np.int32),
            "reward": np.zeros((0,), np.float32),
            "done": np.zeros((0,), bool),
            "delivered": np.zeros((0,), bool),
        }
    return {
        "obs": np.concatenate(obs_all, axis=0),
        "action": np.concatenate(act_all, axis=0),
        "legal_mask": np.concatenate(mask_all, axis=0),
        "episode_id": np.concatenate(ep_all, axis=0),
        "reward": np.concatenate(rew_all, axis=0),
        "done": np.concatenate(done_all, axis=0),
        "delivered": np.asarray(del_flags, bool),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export BC teacher dataset for RL Push-Skill (obs_v1)")
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--family", default="push_cross")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--slip-p", type=float, default=0.7)
    ap.add_argument("--noise-json", default=None, help="Optional e3a_noise_v1.json path")
    ap.add_argument("--noise-profile", default="nominal", choices=["nominal", "stress", "clean"])
    ap.add_argument("--only-delivered", action="store_true")
    a = ap.parse_args(argv)
    if a.noise_profile == "clean":
        noise = E3aNoiseParams.clean()
    elif a.noise_json:
        noise = E3aNoiseParams.from_json(a.noise_json, profile=a.noise_profile)
    else:
        noise = E3aNoiseParams.stress() if a.noise_profile == "stress" else E3aNoiseParams()
    data = collect_bc(
        episodes=a.episodes, seed=a.seed, family=a.family, max_steps=a.max_steps,
        slip_p=a.slip_p, noise=noise, only_delivered=a.only_delivered,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    del_rate = float(data["delivered"].mean()) if len(data["delivered"]) else 0.0
    print(f"[bc] saved {len(data['action'])} steps from {len(data['delivered'])} eps "
          f"(del={del_rate:.1%}) -> {out}")


if __name__ == "__main__":
    main()
