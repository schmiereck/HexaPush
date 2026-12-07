"""safety_v2.1: the warm-lit beech table no longer reads as a can in the pusher; red and yellow cans still do."""
import glob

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
    assert SAFETY_SPEC_VERSION == "safety_v2.1"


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
    """Runs 43-47: every frame where safety_v2 saw the red can that the overhead camera put in the pusher still fires."""
    n = 0
    for stamp in ("1796634215", "1796634343", "1796634487", "1796634623", "1796634838"):
        d = _episode(stamp)
        for i in np.flatnonzero(d["gt_can_in_pusher"][:, 0]):
            if (int(d["safety_bits"][i]) >> BIT_CAN_IN_PUSHER) & 1:   # recorded bits = safety_v2 tracker output
                assert _live_bit(d, i) == 1
                n += 1
    assert n >= 20
