"""Misst eine Lauf-/Drehaktion auf dem echten RaspClaws: Aktion `--seconds` lang halten, dann STOP + Standby.

Strecke bzw. Winkel misst der Mensch am Tisch; pro Gangzyklus = Messwert / (seconds / cycle_sec).
Abbruch mit Strg+C (stoppt sofort).

    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/measure_gait.py --action FORWARD --seconds 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.s0_runner import RaspClawsHardwareBridge
from sim.safety_detector import ACTION_NAMES, ACTION_STOP

MEASURABLE = ("FORWARD", "BACKWARD", "TURN_LEFT", "TURN_RIGHT", "ARC_LEFT", "ARC_RIGHT", "STRAFE_LEFT", "STRAFE_RIGHT")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action", required=True, choices=MEASURABLE)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--host", default="192.168.2.126")
    args = ap.parse_args()
    if not 0.2 <= args.seconds <= 10.0:
        ap.error("--seconds must be in 0.2..10")

    act = ACTION_NAMES.index(args.action)
    bridge = RaspClawsHardwareBridge(host=args.host)
    try:
        time.sleep(0.5)  # nach wakeup ruhig stehen
        t0 = time.monotonic()
        bridge.apply_action(act)
        while time.monotonic() - t0 < args.seconds:
            time.sleep(0.02)
        t_cmd = time.monotonic() - t0
        bridge.apply_action(ACTION_STOP)
        t_stop = time.monotonic() - t0
        time.sleep(0.8)  # Beine absenken lassen
    except KeyboardInterrupt:
        bridge.apply_action(ACTION_STOP)
        print("[measure_gait] abgebrochen")
        raise
    finally:
        bridge.close()
    print(f"[measure_gait] {args.action}: held {t_cmd:.2f} s, stop sent at {t_stop:.2f} s")


if __name__ == "__main__":
    main()
