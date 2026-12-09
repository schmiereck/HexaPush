"""safety_v2.1..v2.5: beech table is no can; red/pale-yellow/mint-green/sky-blue cans fire across head tilts (0 and -10 deg)."""
import glob
import re

import numpy as np
import pytest

from sim.safety_detector import BIT_CAN_IN_PUSHER, SAFETY_SPEC_VERSION, compute_safety_bits_v1

EP = "data/episodes/live_fsm/"


def _bits(pocket_rgb):
    per = np.full((3, 16, 16), 90, np.uint8)
    per[:, 13:16, 2:14] = np.array(pocket_rgb, np.uint8)[:, None, None]
    fov = np.full((3, 48, 48), 90, np.uint8)
    b, _ = compute_safety_bits_v1(fov, per, 0.0, 0.0)
    return (b >> BIT_CAN_IN_PUSHER) & 1


def test_version():
    assert SAFETY_SPEC_VERSION == "safety_v2.5"


@pytest.mark.parametrize("rgb", [(141, 130, 72), (129, 118, 63), (108, 96, 48), (119, 109, 58)])
def test_lamp_lit_table_is_not_a_can(rgb):
    """Pocket colours measured in live run 50 (steps 27-32, no can in the pusher per the overhead camera)."""
    assert _bits(rgb) == 0


@pytest.mark.parametrize("rgb", [(204, 36, 26), (134, 50, 40), (220, 178, 46), (235, 204, 31), (160, 120, 30)])
def test_red_and_yellow_cans_still_fire(rgb):
    assert _bits(rgb) == 1


def _episode(stamp):
    f = glob.glob(f"{EP}*{stamp}.npz")
    if not f:
        pytest.skip("live episode not present locally")
    return np.load(f[0])


def _live_bit(d, i):
    b, _ = compute_safety_bits_v1(d["fovea_rgb"][i], d["periph_rgb"][i], float(d["head_pan_deg"][i]),
                                  float(d["head_tilt_deg"][i]))
    return (b >> BIT_CAN_IN_PUSHER) & 1


def test_live_run50_false_alarm_gone():
    d = _episode("1796638327")
    assert not d["gt_can_in_pusher"][27:33].any()
    assert all(_live_bit(d, i) == 0 for i in range(27, 33))


def test_live_yellow_scan_still_fires():
    """Real ochre yellow can centred in the pusher (live scan, head straight): hue 62-65 deg, sat ~0.54."""
    f = glob.glob("data/episodes/live_scan/*can_yellow_pusher_centre_1796553537.npz")
    if not f:
        pytest.skip("live scan not present locally")
    d = np.load(f[0])
    idx = [i for i in range(len(d["head_pan_deg"])) if abs(d["head_pan_deg"][i]) < 1 and d["head_tilt_deg"][i] > -1]
    assert idx and any(_live_bit(d, i) for i in idx)


def test_live_red_captures_unchanged():
    """Runs 43-47: red captures that safety_v2 saw in the pusher still fire (except 1796634838 t=60, a 6-col + 2-px gap artifact)."""
    hits = n = 0
    for stamp in ("1796634215", "1796634343", "1796634487", "1796634623", "1796634838"):
        d = _episode(stamp)
        for i in np.flatnonzero(d["gt_can_in_pusher"][:, 0]):
            if (int(d["safety_bits"][i]) >> BIT_CAN_IN_PUSHER) & 1:   # recorded bits = safety_v2 tracker output
                hits += _live_bit(d, i)
                n += 1
    assert n >= 20 and hits >= n - 1, (hits, n)


@pytest.mark.parametrize("rgb", [(150, 230, 150), (120, 200, 110), (40, 180, 230), (60, 200, 250)])
def test_green_and_sky_blue_cans_fire(rgb):
    """safety_v2.2: real mint green (hue ~90-140) and sky blue (hue ~190-200, bright) in the pusher."""
    assert _bits(rgb) == 1


@pytest.mark.parametrize("rgb", [(60, 90, 100), (90, 95, 92), (30, 60, 70)])
def test_dark_or_grey_cyan_is_not_a_can(rgb):
    assert _bits(rgb) == 0


def _scan_hits(colour):
    hits = n = 0
    for f in glob.glob(f"data/episodes/live_scan/*can_{colour}_pusher_dir*_*.npz"):
        d = np.load(f)
        for i in range(len(d["moving"])):
            if not d["moving"][i]:
                n += 1
                hits += _live_bit(d, i)
    if n == 0:
        pytest.skip("pusher scans not present locally")
    return hits, n


@pytest.mark.parametrize("colour,min_share", [("green", 0.50), ("blue", 0.45), ("yellow", 0.25), ("red", 0.15)])
def test_pusher_scans_recall(colour, min_share):
    """4 headings x lamp on/off, resting frames (2026-12-07): v2.2 green 139/240, blue 132/240 (v2.1: 15, 12)."""
    hits, n = _scan_hits(colour)
    assert hits / n >= min_share, (hits, n)


def test_no_false_capture_vote_on_live_runs():
    """All live runs (43+, incl. tilt ~ -10 deg), steps with no can in or right in front of the pusher: never 3 bits in 8."""
    files = sorted(glob.glob(f"{EP}live_fsm_live_task*_*.npz"))
    if not files:
        pytest.skip("live episodes not present locally")
    checked = 0
    for f in files:
        d = np.load(f)
        if "gt_can_in_pusher" not in d:
            continue
        checked += 1
        tcan = int(d["task_id"][0]) // 2
        cv = d["gt_cans_valid"] if "gt_cans_valid" in d else np.ones((len(d["head_tilt_deg"]), 4), dtype=bool)
        free = (~d["gt_can_in_pusher"].any(1)) & cv[:, tcan]
        r, cans = d["gt_robot_xy_yaw"], d["gt_cans_xy"]
        for i in range(len(free)):                 # also skip a can right in front of the pusher (< 0.30 m, |y| < 7 cm)
            if not free[i] or np.isnan(r[i, 0]):
                free[i] = False
                continue
            c, s_ = np.cos(r[i, 2]), np.sin(r[i, 2])
            dx, dy = cans[i, :, 0] - r[i, 0], cans[i, :, 1] - r[i, 1]
            rx, ry = c * dx + s_ * dy, -s_ * dx + c * dy
            valid_c = ~np.isnan(rx)
            if np.any(valid_c & (rx > 0.07) & (rx < 0.30) & (np.abs(ry) < 0.07)):
                free[i] = False
        bits = np.array([_live_bit(d, i) if free[i] else 0 for i in range(len(free))])
        for t in range(len(bits)):
            assert bits[max(0, t - 7):t + 1].sum() < 3, (f, t)
    assert checked > 0


def test_tilt_down_shifted_pocket_and_awb_red_vs_purple():
    """safety_v2.3 synthetic check:
    - At tilt = -9.93 deg, a can lid in rows 8:11 above a grey metal rim (rows 10:12) and shadowed bottom (13:16) fires 1,
      while the same image at tilt = 0.0 deg (expecting lid in 13:16) fires 0.
    - Picamera2 AWB-shifted close-up red (hue ~328 deg) fires 1, whereas true purple clutter (hue ~290 deg) fires 0."""
    fov = np.full((3, 48, 48), 90, np.uint8)
    per = np.full((3, 16, 16), 85, np.uint8)
    per[:, 8:11, 3:13] = np.array([196, 88, 144], np.uint8)[:, None, None]    # AWB close-up red lid (hue ~329 deg, sat ~0.55)
    per[:, 11:13, 2:14] = np.array([175, 178, 188], np.uint8)[:, None, None]  # 5 mm grey metal rim

    b_down, diag_down = compute_safety_bits_v1(fov, per, 0.0, -9.93)
    b_flat, _ = compute_safety_bits_v1(fov, per, 0.0, 0.0)
    assert ((b_down >> BIT_CAN_IN_PUSHER) & 1) == 1
    assert diag_down["can_pocket_r0"] == 8.0
    assert ((b_flat >> BIT_CAN_IN_PUSHER) & 1) == 0

    # True purple/violet furniture (hue ~288 deg) stays rejected at both tilts
    per_purple = np.full((3, 16, 16), 85, np.uint8)
    per_purple[:, 8:16, 2:14] = np.array([135, 50, 195], np.uint8)[:, None, None]
    for t_deg in (0.0, -9.93):
        bp, _ = compute_safety_bits_v1(fov, per_purple, 0.0, t_deg)
        assert ((bp >> BIT_CAN_IN_PUSHER) & 1) == 0


def test_tilt_down_sliding_mid_rows_knuckle_and_row15_rejection():
    """safety_v2.4 synthetic checks (2026-12-09):
    - Mid-row lid (rows 9:12 above silver rim in 13:14, like live 1796818680) fires 1 at tilt = -9.93 deg.
    - Lateral/knuckle can on left half (cols 3:9) + isolated dark edge noise at col 13 (like 1796818316 t=61-62) fires 0.
    - Bottom-row floor/chassis glare (rows 13:16 with row 15 full, like 1796841848) fires 0 at tilt = -9.93 deg.
    - Distant centered 6-col can (18/36 = 0.50 < 0.52, like MuJoCo rx >= 0.24 m) fires 0."""
    fov = np.full((3, 48, 48), 90, np.uint8)

    # 1) Mid-row centered lid (rows 9:12, cols 3:13) above silver metal rim (rows 13:15) -> fires 1!
    per_mid = np.full((3, 16, 16), 85, np.uint8)
    per_mid[:, 9:12, 3:13] = np.array([204, 36, 26], np.uint8)[:, None, None]
    per_mid[:, 13:15, 2:14] = np.array([175, 178, 188], np.uint8)[:, None, None]
    b_mid, dg_mid = compute_safety_bits_v1(fov, per_mid, 0.0, -9.93)
    assert ((b_mid >> BIT_CAN_IN_PUSHER) & 1) == 1
    assert dg_mid["can_pocket_r0"] == 9.0

    # 2) Lateral knuckle can (cols 3:9 -> 6 cols left-biased) + isolated noise at col 13 -> fires 0!
    per_kn = np.full((3, 16, 16), 85, np.uint8)
    per_kn[:, 9:15, 3:9] = np.array([204, 36, 26], np.uint8)[:, None, None]
    per_kn[:, 9:15, 13:14] = np.array([120, 200, 110], np.uint8)[:, None, None]
    b_kn, _ = compute_safety_bits_v1(fov, per_kn, 0.0, -9.93)
    assert ((b_kn >> BIT_CAN_IN_PUSHER) & 1) == 0

    # 3) Bottom-row glare (row 15 full, row 14 partial, rows 8:13 empty) -> fires 0 at tilt = -9.93 deg!
    per_r15 = np.full((3, 16, 16), 85, np.uint8)
    per_r15[:, 14:16, 2:14] = np.array([135, 162, 105], np.uint8)[:, None, None]
    b_r15, _ = compute_safety_bits_v1(fov, per_r15, 0.0, -9.93)
    assert ((b_r15 >> BIT_CAN_IN_PUSHER) & 1) == 0

    # 4) Centered 6-col distant can (cols 5:11 -> 18/36 = 0.50 < 0.52) -> fires 0!
    per_far = np.full((3, 16, 16), 85, np.uint8)
    per_far[:, 8:15, 5:11] = np.array([204, 36, 26], np.uint8)[:, None, None]
    b_far, _ = compute_safety_bits_v1(fov, per_far, 0.0, -9.93)
    assert ((b_far >> BIT_CAN_IN_PUSHER) & 1) == 0


@pytest.mark.parametrize(
    "stamp,min_recall",
    [
        ("1796746880", 0.60),   # v2.2: 2/35 = 0.06 -> v2.3: 18/35 = 0.51 -> v2.4: 23/35 = 0.66
        ("1796755812", 0.55),   # v2.2: 0/48 = 0.00 -> v2.3/v2.4: 28/48 = 0.58 (tilt 0, AWB red)
        ("1796755934", 0.50),   # v2.2: 0/60 = 0.00 -> v2.4: 30/60 = 0.50
        ("1796756061", 0.55),   # v2.2: 0/34 = 0.00 -> v2.4: 19/34 = 0.56
        ("1796803287", 0.90),   # v2.2: 7/42 = 0.17 -> v2.4: 39/42 = 0.93
        ("1796818680", 0.80),   # v2.3: 7/35 = 0.20 -> v2.4: 31/35 = 0.89 (mid-row lid 9:12 above silver rim)
    ],
)
def test_live_tilt_down_and_awb_red_recall(stamp, min_recall):
    """Live runs from 2026-12-08/09 where v2.2/v2.3 dropped with head down (tilt ~ -9.93 deg) or AWB red."""
    d = _episode(stamp)
    tilts = d["head_tilt_deg"]
    gt_in = d["gt_can_in_pusher"].any(1)
    mask = gt_in & (tilts <= -3.0) if np.any(gt_in & (tilts <= -3.0)) else gt_in
    idx = np.flatnonzero(mask)
    assert len(idx) >= 10
    hits = sum(_live_bit(d, int(i)) for i in idx)
    assert hits / len(idx) >= min_recall, (stamp, hits, len(idx))


def test_live_1796818316_no_knuckle_false_alarms():
    """Live run 1796818316 (head down, red can outside left prong at ry=+8..9 cm, steps 61-62 & 104-105): 0 false bits."""
    d = _episode("1796818316")
    gt_v = d["gt_valid"].astype(bool)
    gt_in = d["gt_can_in_pusher"].any(1)
    tcan = int(d["task_id"][0]) // 2
    cv = d["gt_cans_valid"][:, tcan]
    neg_idx = np.flatnonzero(gt_v & (~gt_in) & cv)
    assert len(neg_idx) >= 80
    fps = [int(i) for i in neg_idx if _live_bit(d, int(i)) == 1]
    assert fps == [], f"Unexpected false alarms in 1796818316: {fps}"


def test_pale_yellow_under_lamp_vs_greenish_wood_and_two_can_gap():
    """safety_v2.5 synthetic checks (2026-12-09):
    - Lamp-lit pale yellow lid (G >= 225, G-R >= 14, G-B >= 32, hue ~100-125 deg) fires 1.
    - Greenish-AWB empty beech table (140,166,124 / 174,196,161 / 226,236,202) and LOOK_V6 white rail (235,238,213) fire 0.
    - Two disjoint cans on left/right of empty pusher center (like 1796844918 t=42-45) fire 0 at tilt = 0 deg."""
    for rgb in ((206, 250, 204), (198, 247, 210), (212, 244, 182)):
        assert _bits(rgb) == 1
    for rgb in ((140, 166, 124), (174, 196, 161), (226, 236, 202), (235, 238, 213), (242, 242, 230)):
        assert _bits(rgb) == 0

    fov = np.full((3, 48, 48), 90, np.uint8)
    per = np.full((3, 16, 16), 90, np.uint8)
    per[:, 13:16, 2:6] = np.array([120, 200, 110], np.uint8)[:, None, None]   # left green can (4 cols)
    per[:, 13:16, 10:14] = np.array([40, 180, 230], np.uint8)[:, None, None]  # right blue can (4 cols), 4-col empty gap
    b, _ = compute_safety_bits_v1(fov, per, 0.0, 0.0)
    assert ((b >> BIT_CAN_IN_PUSHER) & 1) == 0


def test_live_pale_yellow_1796845195_and_no_wood_false_alarms():
    """Live yellow run 1796845195 (v2.4: 0/32 -> v2.5: 14/32 >= 40%) and 3 no-contact yellow runs (<= 2 FP total)."""
    d95 = _episode("1796845195")
    idx = np.flatnonzero(d95["gt_valid"].astype(bool) & d95["gt_can_in_pusher"][:, 3])
    assert len(idx) >= 25
    hits = sum(_live_bit(d95, int(i)) for i in idx)
    assert hits / len(idx) >= 0.40, (hits, len(idx))

    neg_fp = 0
    for st in ("1796842683", "1796843037", "1796844655"):
        dn = _episode(st)
        tcan = int(dn["task_id"][0]) // 2
        m = dn["gt_valid"].astype(bool) & (~dn["gt_can_in_pusher"].any(1)) & dn["gt_cans_valid"][:, tcan]
        neg_fp += sum(_live_bit(dn, int(i)) for i in np.flatnonzero(m))
    assert neg_fp <= 2, neg_fp
