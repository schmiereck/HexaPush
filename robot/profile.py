"""The robot profile: one versioned file (profiles/NAME.json) with everything that is the same in every run.

A changed value means a new file name; recordings carry the name and every value that a run set differently.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(r"C:\Users\thomas\OneDrive\Dokumente\#Projekte\NetResearch\data\hexapush")      # networks (not in git)
H1 = {"home_e3a_weights": "e3a_h8all_v18c@1_s1.pt", "home_e3a_yaw_var_scale": 1.5}           # comparison without gyro


def load(name: str) -> dict:
    p = json.loads((ROOT / "profiles" / f"{name}.json").read_text(encoding="utf-8"))
    if p["name"] != name:
        raise ValueError(f"profile {name}: the file says {p['name']}")
    return p


def live_defaults(name: str, home_e3a: str | None = None) -> dict:
    """Defaults for live_fsm's parser. "vo" is the same robot with the turn from the pictures; with h1 everything that needs GyroPose is off."""
    p = load(name)
    d = dict(p["live"])
    d["rl_weights"] = str(DATA / d["rl_weights"])
    if home_e3a not in (None, d["home_e3a"]):
        d["home_e3a"] = home_e3a
        if home_e3a == "h1":
            for k in p["needs_gyro"]:
                d[k] = None if isinstance(d[k], str) else False
            d.update(H1, home_e3a_weights=str(DATA / H1["home_e3a_weights"]))
    return d


def label(name: str, args) -> str:
    """Name for the recording, with every value that differs from the profile."""
    d = live_defaults(name, args.home_e3a)
    diff = [f"{k}={getattr(args, k)}" for k, v in sorted(d.items()) if str(getattr(args, k)) != str(v)]
    base = load(name)["live"]["home_e3a"]
    return name + ("" if args.home_e3a == base else f"/{args.home_e3a}") + "".join(f" {x}" for x in diff)


def stack_params(name: str | None, bearing_head: str | None) -> dict:
    """CommandStack settings that stand in the profile only, without a switch. The factor on the goal bearing while a can is
    carried belongs to one bearing head and never applies to another."""
    p = load(name) if name else {}
    c = p.get("goal_bearing_carrying")
    return {"goal_bearing_carrying": float(c["factor"]) if c and c["head"] == bearing_head else 1.0,
            "beside_fails_m": p.get("beside_fails_m")}


def capture_params(d: dict):
    from robot.capture import CaptureParams
    return CaptureParams(window=d["capture_window"], votes=d["capture_votes"],
                         pixel_gate=d["capture_pixel_gate"] if d["capture_learned"] else None,
                         gate_colors=tuple(int(t) for t in d["capture_pixel_gate_colors"].replace(",", " ").split()),
                         head_needs_pixel=d["capture_head_needs_pixel"], head_votes=d["capture_head_votes"],
                         pixel_strong=d["capture_pixel_strong"], pixel_strong_maxdist=d["capture_pixel_strong_maxdist"])


def sim_player(d: dict) -> str:
    """Name of the bench player that runs the same command stack (gyro profiles)."""
    if d["home_e3a"] != "gyro" or not d["commands"] or d["side_steps"] not in (0, 12):
        raise ValueError("no bench player for this profile")
    parts = (("stack_look_head", "headlook"), ("commands", "rl_cmd"), ("side_steps", "side"), ("capture_map", "map"),
             ("commands", "unwind"), ("can_bearing", "canb"), ("wall_map", "wmap"), ("rail_pose", "railp"))
    return "stack_gyro" + "".join(f"_{v}" for k, v in parts if d[k])
