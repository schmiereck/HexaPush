"""profiles/*.json: live_fsm and the bench read the same values; the shared grab vote decides as the old inline code."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot.capture import CaptureParams, CaptureVote, capture_vote, head_thresholds, head_votes_fire, pixel_strong_fires
from robot.profile import ROOT, capture_params, label, live_defaults, load, sim_player, stack_params


def test_every_profile_file_is_a_live_fsm_setting():
    text = (ROOT / "robot" / "live_fsm.py").read_text(encoding="utf-8")
    for f in (ROOT / "profiles").glob("*.json"):
        p = load(f.stem)
        for k in p["live"]:
            assert f'"--{k.replace("_", "-")}"' in text, k
        assert set(p["provisional"]) | set(p["needs_gyro"]) <= set(p["live"])


def test_h1_switches_off_what_needs_the_gyro():
    d = live_defaults("robot_v1", "h1")
    assert d["home_e3a"] == "h1" and d["bearing_head"] is None and d["home_e3a_yaw_var_scale"] == 1.5
    assert not (d["can_bearing"] or d["wall_map"] or d["rail_pose"])
    assert d["side_steps"] == 12


def test_without_a_gyro_the_pictures_give_the_turn_and_nothing_else_changes():
    a, b = live_defaults("robot_v4"), live_defaults("robot_v4", "vo")
    assert {k for k in a if a[k] != b[k]} == {"home_e3a"} and b["home_e3a"] == "vo" and a.keys() == b.keys()
    assert label("robot_v4", SimpleNamespace(**b)) == "robot_v4/vo"


def test_label_names_what_a_run_set_differently():
    d = live_defaults("robot_v1")
    assert label("robot_v1", SimpleNamespace(**d)) == "robot_v1"
    assert label("robot_v1", SimpleNamespace(**dict(d, side_steps=0))) == "robot_v1 side_steps=0"
    assert label("robot_v1", SimpleNamespace(**live_defaults("robot_v1", "h1"))) == "robot_v1/h1"


def test_bench_player_of_the_profile():
    assert sim_player(live_defaults("robot_v1")) == "stack_gyro_headlook_rl_cmd_side_map_unwind_canb_wmap_railp"


def test_values_without_a_switch():
    def factor(name, head):
        return stack_params(name, head)["goal_bearing_carrying"]
    assert load("robot_v3")["live"] == load("robot_v2")["live"] == load("robot_v1")["live"]
    assert factor("robot_v2", "b1@0") == factor("robot_v3", "b1@0") == 1.27
    assert factor("robot_v2", "b2@0") == factor("robot_v2", None) == factor("robot_v1", "b1@0") == factor(None, "b1@0") == 1.0
    assert live_defaults("robot_v2", "h1")["bearing_head"] is None          # h1 takes no bearing head, so no factor
    assert [stack_params(p, None)["beside_fails_m"] for p in ("robot_v1", "robot_v2", "robot_v3", None)] == [None, None, 0.105, None]


def test_robot_v4_is_robot_v3_with_the_new_pusher_net():
    a, b = load("robot_v3"), load("robot_v4")
    assert {k: v for k, v in b["live"].items() if a["live"].get(k) != v} == {"cip_encoder": "evC@0", "capture_head_needs_pixel": False}
    assert a["live"].keys() == b["live"].keys()
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"name", "about", "live"}


def test_robot_v5_is_robot_v4_with_a_second_push_net():
    a, b = load("robot_v4"), load("robot_v5")
    assert {k: v for k, v in b["live"].items() if a["live"].get(k) != v} == {"rl_weights": "rl/e6_t2r2.npz"} and a["live"].keys() == b["live"].keys()
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"name", "about", "live"}


def test_thresholds_per_colour():
    per_colour = {"ok": True, "thr": 0.893, "thr_color": [0.817, 0.747, 0.893, 0.883]}
    assert head_thresholds(per_colour) == pytest.approx([0.817, 0.747, 0.893, 0.883])
    assert head_thresholds({"ok": True, "thr": 0.5}).tolist() == [0.5] * 4          # the old pusher nets
    assert head_thresholds(per_colour, 0.6) == pytest.approx([0.6] * 4)             # --capture-learned-thr wins


def old_inline(steps, p, thr):
    """The code that stood in live_fsm until HexaPush 44da369."""
    cip_h, px_h, di_h, he_h, out = [], [], [], [], []
    for px, lp, tc, code, phase, tag, reback in steps:
        gate_on = tc in p.gate_colors
        cip, _ = capture_vote(px, lp, tc, thr if thr is not None else 1.0, p.pixel_gate if gate_on else None,
                              head_needs_pixel=p.head_needs_pixel and gate_on)
        if phase in ("push_goal", "push_point"):
            cip_h, px_h, di_h, he_h = [], [], [], []
            out.append(bool(cip))
        elif phase in ("release", "reback", "home", "home_face", "done") or tag in ("release", "reback") or reback > 0:
            cip_h, px_h, di_h, he_h = [], [], [], []
            out.append(False)
        else:
            cip_h = (cip_h + [cip])[-p.window:]
            votes = sum(cip_h)
            px_h = (px_h + [px])[-p.window:]
            di_h = (di_h + [(code >> 4) & 3])[-p.window:]
            if gate_on and votes < p.votes and pixel_strong_fires(px_h, di_h, p.pixel_strong, p.pixel_strong_maxdist):
                votes = p.votes
            he_h = (he_h + [bool(lp is not None and thr is not None and float(lp[tc]) >= thr)])[-p.window:]
            if votes < p.votes and head_votes_fire(he_h, p.head_votes):
                votes = p.votes
            out.append(votes >= p.votes)
    return out


@pytest.mark.parametrize("seed", range(40))
def test_vote_as_the_old_inline_code(seed):
    rng = np.random.default_rng(seed)
    p = capture_params(live_defaults("robot_v1")) if seed % 2 else CaptureParams(head_votes=2, pixel_strong=5)
    thr = None if seed % 5 == 0 else 0.5
    tc, level, steps = int(rng.integers(4)), rng.uniform(0.1, 0.95), []
    for _ in range(300):
        phase = "search" if rng.random() < 0.93 else str(rng.choice(["push_goal", "release", "home", "done"]))
        steps.append((bool(rng.random() < level), None if rng.random() < 0.1 else rng.random(4) * level * 1.2, tc,
                      int(rng.integers(4096)) & (0xFFF if rng.random() < 0.2 else 0xFDF), phase,
                      "release" if rng.random() < 0.02 else "grab", int(rng.random() < 0.02)))
    v = CaptureVote(p)
    new = [v.step(px, lp, k, thr, code, SimpleNamespace(phase=ph, _reback_left=rb), tag)
           for px, lp, k, code, ph, tag, rb in steps]
    assert new == old_inline(steps, p, thr)
    assert True in new and False in new
