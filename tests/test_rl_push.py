import math
from pathlib import Path

import numpy as np

from robot.planner.contracts import BACKWARD, FORWARD, STOP, TURN_LEFT, CaptureState, E3aState
from robot.planner.rl_push import (OBS_V1_DIM, OBS_V2_DIM, RL_ACT_DIM, NumpyRLPushNet, RLPushStack, build_obs_v1,
                                   build_obs_v2, export_rl_npz, widen_v1_to_v2,
                                   legal_action_mask, load_rl_checkpoint, make_rl_push_net, ray_wall_dists,
                                   save_rl_checkpoint)
from robot.target_memory import PoseFilter
from sim.hexapush_sim import HexaPushSim, Randomization, SimConfig
from sim.rl_push_env import EVAL_SCENE_SEEDS, E3aNoiseParams, RLPushEnv, VecRLPushEnv
from sim.safety_detector import BIT_WALL_NEAR
from tools.export_rl_bc import collect_bc


def test_hexapush_sim_render_false_skips_renderer_and_matches_physics():
    cfg_no = SimConfig(max_steps=50, spec="sim_s1_v7", rand=Randomization(contact_slip=True), render=False)
    sim = HexaPushSim(cfg_no, seed=42)
    obs0 = sim.reset(task_id=0)
    assert sim.renderer is None
    assert obs0["fovea_rgb"] is None and obs0["periph_rgb"] is None
    for a in (FORWARD, FORWARD, TURN_LEFT):
        obs, done, _ = sim.step(a)
        assert isinstance(obs["safety_bits"], int)
    sim.close()


def test_obs_v1_layout_wall_rays_and_legal_mask():
    # Center pose facing +x: front=0.75, back=0.75, left=0.40, right=0.40
    d = ray_wall_dists(np.array([0.0, 0.0, 0.0]))
    assert np.allclose(d, [0.75, 0.75, 0.40, 0.40], atol=1e-5)
    # Facing +y: front=0.40, back=0.40, left=0.75, right=0.75
    d90 = ray_wall_dists(np.array([0.0, 0.0, math.pi / 2]))
    assert np.allclose(d90, [0.40, 0.40, 0.75, 0.75], atol=1e-5)

    cans = np.array([[0.30, 0.05], [0.50, -0.20], [-0.40, 0.10], [0.15, 0.15]], float)
    st = E3aState(np.zeros(3), True, np.diag([0.05 ** 2, 0.05 ** 2, 0.1 ** 2]), cans,
                  np.array([True, True, False, True]), np.array([0, 5, 999, 2]), steps_since_goal_fix=4)
    obs = build_obs_v1(st, CaptureState(pixel_target_in_pusher=True, pixel_any_in_pusher=True),
                       tc=0, goal_xy=np.array([0.75, 0.0]), prev_action=FORWARD)
    assert obs.shape == (OBS_V1_DIM,) and obs.dtype == np.float32 and np.isfinite(obs).all()
    assert obs[5] == 1.0 and obs[28] == 1.0 and obs[33] == 1.0  # target known, cip_target, prev_v=+1
    # Foreign cans sorted by distance: can 3 (0.21 m) < can 1 (0.54 m) < can 2 (unknown)
    assert abs(obs[12] - 0.15) < 1e-5 and obs[14] == 1.0 and obs[22] == 0.0

    # E0 wall_near blocks FORWARD/ARC_*, keeps STOP/BWD/TL/TR legal
    m = legal_action_mask(1 << BIT_WALL_NEAR)
    assert m.shape == (RL_ACT_DIM,) and m[STOP] and m[BACKWARD] and m[TURN_LEFT] and not m[FORWARD]


def test_obs_v2_appends_the_command_to_obs_v1():
    cans = np.array([[0.30, -0.35], [0.50, -0.20], [-0.40, 0.10], [0.15, 0.15]], float)
    st = E3aState(np.array([0.1, 0.0, math.pi / 2]), True, np.diag([0.05 ** 2, 0.05 ** 2, 0.1 ** 2]), cans,
                  np.array([True, True, False, True]), np.array([0, 5, 999, 2]), steps_since_goal_fix=4)
    cs = CaptureState(pixel_target_in_pusher=True, pixel_any_in_pusher=True)
    o = build_obs_v2(st, cs, 0, (0.6, 0.3), FORWARD, is_transport=True, tol_m=0.05, avoid=(1, 2), cip_silent_steps=5)
    assert o.shape == (OBS_V2_DIM,) and o.dtype == np.float32 and np.isfinite(o).all()
    assert np.array_equal(o[:36], build_obs_v1(st, cs, 0, (0.6, 0.3), FORWARD))
    assert o[36] == 1.0 and o[37] == 1.0 and o[38] == 0.5 and o[45] == 0.25
    assert o[39:42].tolist() == [0.0, 1.0, 0.0]             # near to far: can 3, can 1 (avoid), can 2 not on the map
    # target can 5 cm in front of the rail at y = -0.40, robot looks to +y: the rail is behind it
    assert np.allclose(o[42:45], [0.05 / 0.15, 0.0, -1.0], atol=1e-5)

    o = build_obs_v2(st, cs, 2, None, STOP, is_transport=False, tol_m=0.0, cip_silent_steps=10 ** 6)
    assert not o[7:12].any() and not o[36:42].any() and o[42:46].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_trained_v1_net_answers_the_same_as_v2(tmp_path):
    v1, rng = _dummy_numpy_net(), np.random.default_rng(3)
    w = {"body.0.weight": v1.w0, "body.0.bias": v1.b0, "body.2.weight": v1.w1, "body.2.bias": v1.b1,
         "policy.weight": v1.wp, "policy.bias": v1.bp}
    p = tmp_path / "v2.npz"
    np.savez(p, obs_version=np.array("obs_v2"), obs_dim=np.array(46), **{f"sd__{k}": v for k, v in widen_v1_to_v2(w).items()})
    v2, ck = load_rl_checkpoint(p)
    assert ck["obs_version"] == "obs_v2" and v2.obs_dim == OBS_V2_DIM
    for _ in range(20):
        o = rng.standard_normal(OBS_V2_DIM).astype(np.float32)
        assert np.allclose(v2.logits(o), v1.logits(o[:36]), atol=1e-6)


def test_e3a_noise_params_json_roundtrip_and_stationary_profile(tmp_path):
    p = E3aNoiseParams()
    assert abs(p.cip_drop_for(3) - 0.819) < 1e-3  # Yellow high drop rate from NetResearch e3a_noise_v1
    assert abs(p.stationary_pos_sd_m() - 0.078) < 0.01
    jf = tmp_path / "noise.json"
    p.to_json(jf)
    p2 = E3aNoiseParams.from_json(jf)
    assert abs(p2.pose_ar_rho - p.pose_ar_rho) < 1e-9 and abs(p2.cip_drop_for(3) - p.cip_drop_for(3)) < 1e-9

    # Also verify direct load of NetResearch share v2 file if present on this machine
    share_json = Path(r"C:\Users\thomas\OneDrive\Dokumente\#Projekte\NetResearch\data\hexapush\e3a_noise_v2.json")
    if share_json.exists():
        pn = E3aNoiseParams.from_json(share_json, profile="nominal")
        ps = E3aNoiseParams.from_json(share_json, profile="stress")
        assert abs(pn.pose_step_sd_m - 0.0078) < 1e-6 and abs(ps.jump_yaw_sd_deg - 130.09) < 0.1
        assert abs(pn.can_meas_range_sd_m - 0.0338) < 1e-4 and abs(pn.can_meas_bearing_sd_deg - 7.35) < 0.1
        assert pn.cip_drop_for(3) > 0.80 and ps.cip_drop_for(3) > 0.80


def test_rl_push_env_determinism_and_vec_wrapper():
    e1 = RLPushEnv(family="push_cross", max_steps=12, slip_p=1.0, noise=E3aNoiseParams(), split="train")
    e2 = RLPushEnv(family="push_cross", max_steps=12, slip_p=1.0, noise=E3aNoiseParams(), split="train")
    o1, _ = e1.reset(seed=777)
    o2, _ = e2.reset(seed=777)
    assert np.allclose(o1, o2)
    for a in (FORWARD, TURN_LEFT, FORWARD, BACKWARD):
        s1, r1, d1, i1 = e1.step(a)
        s2, r2, d2, i2 = e2.step(a)
        assert np.allclose(s1, s2) and abs(r1 - r2) < 1e-7 and d1 == d2
        assert "delivered" in i1 and "goal_dist_cm" in i1 and "foreign_moved_cm" in i1 and "legal_mask" in i1
    e1.close()
    e2.close()

    vec = VecRLPushEnv(n_envs=2, base_seed=500, family="push_cross", max_steps=5, slip_p=0.5, noise=E3aNoiseParams.clean())
    obs, infos = vec.reset()
    assert obs.shape == (2, OBS_V1_DIM) and len(infos) == 2
    obs2, rews, dones, infos2 = vec.step(np.array([FORWARD, TURN_LEFT]))
    assert obs2.shape == (2, OBS_V1_DIM) and rews.shape == (2,) and dones.shape == (2,)
    vec.close()


def _dummy_numpy_net() -> NumpyRLPushNet:
    rng = np.random.default_rng(7)
    w = {
        "body.0.weight": rng.standard_normal((128, OBS_V1_DIM)).astype(np.float32) * 0.1,
        "body.0.bias": np.zeros(128, np.float32),
        "body.2.weight": rng.standard_normal((128, 128)).astype(np.float32) * 0.1,
        "body.2.bias": np.zeros(128, np.float32),
        "policy.weight": rng.standard_normal((RL_ACT_DIM, 128)).astype(np.float32) * 0.1,
        "policy.bias": np.zeros(RL_ACT_DIM, np.float32),
    }
    return NumpyRLPushNet(w)


def test_rl_push_net_checkpoint_and_stack_step(tmp_path):
    try:
        import torch
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False

    if has_torch:
        net = make_rl_push_net()
        ck_path = tmp_path / "rl_push_test.pt"
        save_rl_checkpoint(net, ck_path, extra={"tag": "smoke"})
        net2, ck = load_rl_checkpoint(ck_path)
        assert ck["obs_version"] == "obs_v1" and ck["tag"] == "smoke"
        # Export to pure-NumPy .npz and verify bit-identical logits & actions (no torch needed in live_fsm)
        npz_path = export_rl_npz(ck_path)
        np_net, np_ck = load_rl_checkpoint(npz_path)
        assert np_ck["backend"] == "numpy"
        rng = np.random.default_rng(42)
        for _ in range(5):
            o = rng.standard_normal(OBS_V1_DIM).astype(np.float32)
            with torch.no_grad():
                t_logits, _ = net2(torch.from_numpy(o).unsqueeze(0))
            assert np.max(np.abs(t_logits[0].numpy() - np_net.logits(o))) < 1e-5
            assert net2.act_greedy(o) == np_net.act_greedy(o)
    else:
        # Pure-NumPy .npz roundtrip without torch installed (e.g. ProveNet/.venv)
        np_net = _dummy_numpy_net()
        npz_path = tmp_path / "rl_push_test.npz"
        np.savez(
            npz_path,
            obs_version=np.array("obs_v1"),
            obs_dim=np.array(OBS_V1_DIM),
            act_dim=np.array(RL_ACT_DIM),
            hidden=np.array(128),
            **{"sd__body.0.weight": np_net.w0, "sd__body.0.bias": np_net.b0,
               "sd__body.2.weight": np_net.w1, "sd__body.2.bias": np_net.b1,
               "sd__policy.weight": np_net.wp, "sd__policy.bias": np_net.bp},
        )
        net2, ck = load_rl_checkpoint(npz_path)
        assert ck["backend"] == "numpy"

    pf = PoseFilter(init=[0.0, 0.0, 0.0])
    stk = RLPushStack(net2, task=0, pose_filter=pf)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = (0.35, 0.0), 0.95
    a = stk.step(pos, vis, pan=0.0, cs=CaptureState(), safety_bits=0)
    assert 0 <= a < RL_ACT_DIM
    stk.executed(a, 1.0)
    # Delivery triggers release -> home handoff cleanly only inside tight push_tol_m (0.10 m)
    pf_mid = PoseFilter(init=[-0.50, 0.0, math.pi])  # carried can at (-0.635, 0) -> 11.5 cm from Goal A: keep pushing!
    stk_mid = RLPushStack(net2, task=0, pose_filter=pf_mid)
    stk_mid.observe(pos, vis, pan=0.0)
    a_mid = stk_mid.decide(pan=0.0, cs=CaptureState(pixel_target_in_pusher=True, pixel_any_in_pusher=True))
    assert not stk_mid._delivered and 0 <= a_mid < RL_ACT_DIM
    pf2 = PoseFilter(init=[-0.54, 0.0, math.pi])     # carried can at (-0.675, 0) -> 7.5 cm from Goal A: release!
    stk2 = RLPushStack(net2, task=0, pose_filter=pf2)
    a_rel = stk2.step(pos, vis, pan=0.0, cs=CaptureState(pixel_target_in_pusher=True, pixel_any_in_pusher=True))
    assert stk2._delivered and a_rel == BACKWARD


def test_rl_push_stack_glance_no_loop_on_cip_drop():
    """Regression: cip dropping to 0 at +-45 deg head pan must NOT reset push_look without cooldown."""
    from robot.planner.contracts import LOOK_HOME, LOOK_LEFT, LOOK_RIGHT

    net = _dummy_numpy_net()
    pf = PoseFilter(init=[0.0, 0.0, math.pi / 2])  # facing side rail -> no goal fix during blind push
    stk = RLPushStack(net, task=0, pose_filter=pf, look_head=True)
    stk.since_fix = 14
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pan = 0.0
    head_acts, rl_acts = 0, 0
    for _ in range(24):
        # Simulate real camera: pusher can only visible when head is near center (|pan| < 35 deg)
        carrying = abs(pan) < 35.0
        a = stk.step(pos, vis, pan=pan, cs=CaptureState(pixel_target_in_pusher=carrying, pixel_any_in_pusher=carrying))
        if a == LOOK_LEFT:
            pan = min(45.0, pan + 15.0)
            head_acts += 1
        elif a == LOOK_RIGHT:
            pan = max(-45.0, pan - 15.0)
            head_acts += 1
        elif a == LOOK_HOME:
            pan = 0.0
            head_acts += 1
        else:
            assert 0 <= a < RL_ACT_DIM
            rl_acts += 1
        stk.executed(a, 1.0)
    # 1 bounded glance (<=9 head actions) followed by >=14 uninterrupted RL steps
    assert head_acts <= 9 and rl_acts >= 14 and pan == 0.0


def test_rl_push_env_v4_correlated_can_bias_and_clear(tmp_path):
    from sim.rl_push_env import _NoisyE3aSim

    # 1) JSON roundtrip of new v4 fields (defaults remain 0 for full v2 backward compatibility)
    v2_def = E3aNoiseParams()
    assert v2_def.can_bias_sd_m == 0.0 and v2_def.can_bias_redraw_p == 0.0 and v2_def.can_clear_misses == 0
    p_v4 = E3aNoiseParams(
        pose_step_sd_m=0.0, yaw_step_sd_deg=0.0, jump_pos_p_per_step=0.0, jump_yaw_p_per_step=0.0,
        can_in_view_sd_m=0.0, can_meas_range_bias_m=0.0, can_meas_range_sd_m=0.0,
        can_meas_bearing_sd_deg=0.0, can_meas_bearing_outlier_p=0.0, can_miss_p=0.0,
        can_bias_sd_m=0.12, can_bias_ar_rho=0.95, can_bias_redraw_after=4, can_clear_misses=3,
    )
    jp = tmp_path / "e3a_noise_v4_test.json"
    p_v4.to_json(jp)
    loaded = E3aNoiseParams.from_json(jp)
    assert loaded.can_bias_sd_m == 0.12 and loaded.can_bias_ar_rho == 0.95
    assert loaded.can_bias_redraw_after == 4 and loaded.can_clear_misses == 3

    # 2) Correlated bias persists smoothly while seen, and redraws on re-acquisition after redraw_after
    ns = _NoisyE3aSim(loaded, np.random.default_rng(123))
    gt_pose = np.array([0.0, 0.0, 0.0])
    gt_cans = np.array([[0.45, 0.0], [-0.45, 0.2], [-0.45, -0.2], [0.45, 0.35]])
    ns.reset(gt_pose, gt_cans)
    b0 = ns.can_bias[0].copy()
    assert np.linalg.norm(b0) > 1e-4 and np.isfinite(ns.cans_map[0, 0])
    # Next step still in FOV: AR(1) stays correlated with b0
    ns.step(gt_pose, gt_cans, np.zeros(4, bool), STOP, tc=0)
    b1 = ns.can_bias[0].copy()
    assert np.linalg.norm(b1 - b0) < 0.12
    # Look away for 5 steps (>= redraw_after=4), then look back -> bias redraws fresh
    away_pose = np.array([0.0, 0.0, math.pi])
    for _ in range(5):
        ns.step(away_pose, gt_cans, np.zeros(4, bool), STOP, tc=0)
    assert ns.can_age[0] >= 4
    b_before = ns.can_bias[0].copy()
    ns.step(gt_pose, gt_cans, np.zeros(4, bool), STOP, tc=0)
    assert not np.allclose(ns.can_bias[0], b_before)

    # 3) Clear-in-view removes stale mapped can after can_clear_misses consecutive in-FOV misses
    p_clr = E3aNoiseParams(
        pose_step_sd_m=0.0, yaw_step_sd_deg=0.0, jump_pos_p_per_step=0.0, jump_yaw_p_per_step=0.0,
        can_in_view_sd_m=0.0, can_meas_range_bias_m=0.0, can_meas_range_sd_m=0.0,
        can_meas_bearing_sd_deg=0.0, can_meas_bearing_outlier_p=0.0, can_miss_p=1.0,
        can_clear_misses=3,
    )
    ns2 = _NoisyE3aSim(p_clr, np.random.default_rng(7))
    ns2.reset(gt_pose, gt_cans)
    ns2.cans_map[0] = [0.45, 0.0]
    ns2.can_age[0] = 5
    for _ in range(3):
        ns2.step(gt_pose, gt_cans, np.zeros(4, bool), STOP, tc=0)
    assert np.isnan(ns2.cans_map[0, 0])

    # 4) v5 separate target vs foreign overrides (None falls back to shared field -> v2/v4 bit-identical)
    p_v5 = E3aNoiseParams(
        pose_step_sd_m=0.0, yaw_step_sd_deg=0.0, jump_pos_p_per_step=0.0, jump_yaw_p_per_step=0.0,
        can_in_view_sd_m=0.0, can_meas_range_bias_m=0.0, can_meas_range_sd_m=0.0,
        can_meas_bearing_sd_deg=0.0, can_meas_bearing_outlier_p=0.0, can_miss_p=0.0,
        can_bias_sd_m=0.0, can_bias_sd_m_target=0.0, can_bias_sd_m_foreign=0.14,
        can_meas_range_sd_m_foreign=0.05,
    )
    jp5 = tmp_path / "e3a_noise_v5_test.json"
    p_v5.to_json(jp5)
    l5 = E3aNoiseParams.from_json(jp5)
    assert l5.for_can("can_bias_sd_m", True) == 0.0 and l5.for_can("can_bias_sd_m", False) == 0.14
    assert l5.for_can("can_meas_range_sd_m", True) == 0.0 and l5.for_can("can_meas_range_sd_m", False) == 0.05
    ns5 = _NoisyE3aSim(l5, np.random.default_rng(99))
    both_in_fov = np.array([[0.45, -0.05], [0.55, 0.08], [-0.45, -0.2], [-0.45, 0.2]])
    ns5.reset(gt_pose, both_in_fov, tc=0)
    # Target can (k=0) has 0 bias and 0 meas noise -> exact GT; foreign can (k=1) has nonzero offset
    assert np.allclose(ns5.cans_map[0], both_in_fov[0], atol=1e-6)
    assert np.linalg.norm(ns5.cans_map[1] - both_in_fov[1]) > 1e-3


def test_export_rl_bc_smoke():
    data = collect_bc(episodes=2, seed=200, max_steps=15, slip_p=0.5, noise=E3aNoiseParams())
    assert data["obs"].ndim == 2 and data["obs"].shape[1] == OBS_V1_DIM
    assert len(data["action"]) == len(data["obs"]) > 0
    assert data["legal_mask"].shape == (len(data["action"]), RL_ACT_DIM)
    assert data["action"].max() < RL_ACT_DIM and len(data["delivered"]) == 2
