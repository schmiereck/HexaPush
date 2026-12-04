"""Kamera-Latenz am echten RaspClaws messen: Kopf schwenken und Zeit bis zur Bildverschiebung stoppen.

Nur Kopfbewegungen (LOOK_LEFT x2 = 15 Grad, LOOK_HOME), keine Beine. Je Durchgang: 1 s Ruhe,
Kopfbefehl, dann 3 s lang so schnell wie moeglich Bilder holen und die horizontale Verschiebung
gegen das Ruhebild per Phasenkorrelation messen. Latenz = Zeit vom Befehl bis |dx| > Schwelle.
Ausserdem: Bildrate des Streams (neue, nicht identische JPEGs pro Sekunde).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.s0_runner import RaspClawsHardwareBridge  # noqa: E402
from sim.safety_detector import ACTION_LOOK_HOME, ACTION_LOOK_LEFT  # noqa: E402


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _sample(bridge: RaspClawsHardwareBridge, ref: np.ndarray, dur: float, t_cmd: float) -> list[tuple[float, float, bool]]:
    out, prev = [], None
    t_end = time.monotonic() + dur
    while time.monotonic() < t_end:
        rgb, age = bridge.capture_rgb(timeout_ms=200)
        t = time.monotonic() - t_cmd
        g = _gray(rgb)
        new = prev is None or not np.array_equal(g, prev)
        prev = g
        (dx, _), _ = cv2.phaseCorrelate(ref, g)
        out.append((t, float(dx), new and age == 0.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="192.168.2.126")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--thresh-px", type=float, default=15.0)
    args = ap.parse_args()

    bridge = RaspClawsHardwareBridge(host=args.host)
    lat = []
    try:
        bridge.apply_action(ACTION_LOOK_HOME)
        time.sleep(1.5)
        for rep in range(args.reps):
            for act, name in ((ACTION_LOOK_LEFT, "LOOK_LEFT"), (ACTION_LOOK_HOME, "LOOK_HOME")):
                time.sleep(1.0)
                ref = _gray(bridge.capture_rgb()[0])
                base = _sample(bridge, ref, 1.0, time.monotonic())
                fps = sum(n for _, _, n in base) / 1.0
                t_cmd = time.monotonic()
                bridge.apply_action(act)
                s = _sample(bridge, ref, 3.0, t_cmd)
                hit = next((t for t, dx, _ in s if abs(dx) > args.thresh_px), None)
                final = s[-1][1]
                lat.append(hit)
                hs = "none" if hit is None else f"{hit:.2f}"
                print(f"rep {rep} {name:9s} stream_fps~{fps:4.1f}  latency_s={hs}  final_dx={final:6.1f}px  samples={len(s)}", flush=True)
    finally:
        bridge.apply_action(ACTION_LOOK_HOME)
        bridge.close()
    ok = [x for x in lat if x is not None]
    if ok:
        print(f"[latency] median {np.median(ok):.2f} s  min {min(ok):.2f}  max {max(ok):.2f}  ({len(ok)}/{len(lat)} detected)")


if __name__ == "__main__":
    main()
