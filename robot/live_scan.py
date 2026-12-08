"""Beaufsichtigter Datenlauf: Rundum-Drehung an einer Feldposition mit Kopf-Schwenks (Bilder fuer den Encoder).

Wunsch NetResearch (2026-12-06): echte Gegenbeispiele fuer Tor B aus neuen Positionen und Winkeln, ausserdem
Dose-im-Schieber gegen Dose-am-Bein. Keine FSM, kein Encoder, kein policy_server: nur Kamera, Kopf, Drehen, Aufnahme.

Ablauf je Lauf (= eine Feldposition, eigene Episode `live_scan_<pos-id>_<zeit>.npz`):
    fuer jeden Drehschritt i in 0..--turns-1:
        fuer jede Neigung in --tilts (0 = Kopf gerade wie Heimweg, -10 = LOOK_DOWN wie Fangphase):
            fuer jeden Schwenk in --pans (Grad, + = links): Kopf stellen, --head-dt warten, --frames-per-pose Bilder
        Kopf gerade, dann --turn-cycles Gangzyklen TURN_LEFT/RIGHT; waehrend des Drehens alle --dt s ein Bild
        (Bewegungsunschaerfe, `moving` = 1)
    optional --walk-cycles Gangzyklen FORWARD mit Kopf gerade, alle --dt s ein Bild; Sicherheits-Schild wie live
    (Wand nah -> STOP).
`--turns 0` = nur Kopf-Schwenks am Platz (Dosen-Sitzung: Dose von Hand in den Schieber / ans Bein / davor stellen,
je Aufstellung ein Lauf mit eigenem --pos-id, z. B. `can_red_pusher_lamp_on`).

Gespeichert (npz wie live_fsm, plus): pos_id, pos_note, heading0_deg, turn_index, turn_cycles_cum, moving,
pan_target_deg, tilt_target_deg, light; Video mit HUD (.mp4) und ohne HUD (_raw.mp4), Zeile in scan_index.csv.
Pan-Aufloesung: ein Servo-Schritt = 7,5 Grad (look_left/look_right), Neigung -10 = zwei look_down.

`--dry-run`: Kopf bewegt sich, Beine nicht (keine Drehung, kein Laufen).
Abbruch jederzeit mit ESC/x im Vorschaufenster oder Strg+C; danach immer stop_all + Standby.

Aufruf (ProveNet-venv, dort sind cv2 + zmq):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/live_scan.py --pos-id p1 \
        --pos-note "Mitte, 1.0 m vor B" --heading0 0 --turns 10 --turn-cycles 1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.episode_io import EpisodeRecorder
from robot.live_fsm import _hud_frame
from robot.overhead_client import OverheadClient, to_arrays as overhead_arrays
from robot.s0_runner import RaspClawsHardwareBridge
from sim.retina import extract_retina_v1
from sim.safety_detector import (
    ACTION_FORWARD,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    ACTION_NAMES,
    SafetyTrackerV2,
    apply_safety_shield_v1,
)

PAN_STEP_DEG = 7.5  # s0_runner.head_angles_deg: pan_deg = -head_pan_steps * 7.5
TILT_DOWN_STEPS = 2  # zwei look_down = LOOK_DOWN-Aktion = -9.93 Grad (Servo-Anschlag)
WINDOW = "HexaPush live scan (ESC/x = Stop)"


class Abort(Exception):
    pass


def pan_steps_for(pan_deg: float) -> int:
    """Ziel-head_pan_steps fuer einen Schwenk in Grad (+ = links)."""
    return -int(round(pan_deg / PAN_STEP_DEG))


def tilt_steps_for(tilt_deg: float) -> int:
    return -TILT_DOWN_STEPS if tilt_deg <= -5.0 else 0


def pose_order(pans: list[float], tilts: list[float]) -> list[tuple[float, float]]:
    """Schlangenlinie: Schwenks je Neigung abwechselnd hin und zurueck (kurze Kopfwege)."""
    out = []
    for k, tl in enumerate(tilts):
        seq = pans if k % 2 == 0 else pans[::-1]
        out += [(p, tl) for p in seq]
    return out


def _parse_list(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pos-id", required=True, help="eigene Lauf-Id je Feldposition/Aufstellung (Train/Test-Split)")
    ap.add_argument("--pos-note", default="", help="Feldposition/Aufstellung in Worten, z. B. 'Mitte, 0.6 m vor B'")
    ap.add_argument("--heading0", type=float, default=float("nan"), help="grobe Start-Blickrichtung in Grad (0 = auf B)")
    ap.add_argument("--light", default="", help="Licht, z. B. 'lamp_on', 'daylight'")
    ap.add_argument("--turns", type=int, default=10, help="Drehschritte (0 = nur Kopf-Schwenks am Platz)")
    ap.add_argument("--turn-cycles", type=float, default=1.0, help="Gangzyklen je Drehschritt")
    ap.add_argument("--turn-dir", choices=["left", "right"], default="left")
    ap.add_argument("--pans", default="-60,-30,0,30,60",
                    help="Schwenks in Grad (+ = links), Vielfache von 7.5; mit = angeben: --pans=-30,0,30")
    ap.add_argument("--tilts", default="0,-10", help="Neigungen 0 und/oder -10; mit = angeben: --tilts=-10")
    ap.add_argument("--frames-per-pose", type=int, default=1)
    ap.add_argument("--walk-cycles", type=float, default=0.0, help="am Ende so viele Gangzyklen FORWARD (Unschaerfe)")
    ap.add_argument("--hold", type=float, default=1.0, help="Dauer eines Gangzyklus in s (wie live_fsm)")
    ap.add_argument("--dt", type=float, default=0.25, help="Bildabstand waehrend Drehen/Laufen in s")
    ap.add_argument("--head-dt", type=float, default=0.5, help="Wartezeit nach Kopfbewegung in s")
    ap.add_argument("--settle", type=float, default=0.8, help="Wartezeit nach Drehstopp in s (Beine ruhig)")
    ap.add_argument("--dry-run", action="store_true", help="Beine bewegen sich nicht, nur Kopf")
    ap.add_argument("--host", type=str, default="192.168.2.126")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "data" / "episodes" / "live_scan")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--overhead", default=None, metavar="URL",
                    help="Deckenkamera-Orakel (overhead_v1): je Bild zur Bildzeit abfragen, als gt_* speichern; nur Messung")
    args = ap.parse_args()

    pans, tilts = _parse_list(args.pans), _parse_list(args.tilts)
    for p in pans:
        if abs(p / PAN_STEP_DEG - round(p / PAN_STEP_DEG)) > 1e-6 or abs(p) > 90:
            ap.error(f"--pans: {p} ist kein Vielfaches von {PAN_STEP_DEG} in -90..90")
    poses = pose_order(pans, tilts)
    turn_act = ACTION_TURN_LEFT if args.turn_dir == "left" else ACTION_TURN_RIGHT
    n_planned = (max(1, args.turns) * len(poses) * args.frames_per_pose
                 + int(args.turns * args.turn_cycles * args.hold / args.dt) + int(args.walk_cycles * args.hold / args.dt))
    print(f"[live_scan] {args.pos_id}: {args.turns} Drehschritte x {len(poses)} Kopfposen, ~{n_planned} Bilder"
          + ("  (DRY-RUN: Beine stehen)" if args.dry_run else ""))

    mode = "dry" if args.dry_run else "live"
    ep_id = f"live_scan_{mode}_{args.pos_id}_{int(time.time())}"
    rec = EpisodeRecorder(task_id=0, source=f"real_scan_{mode}")
    tracker = SafetyTrackerV2()
    extra: dict[str, list] = {k: [] for k in ("turn_index", "turn_cycles_cum", "moving", "pan_target_deg",
                                               "tilt_target_deg")}
    hud_frames: list[np.ndarray] = []
    raw_frames: list[np.ndarray] = []
    overhead = OverheadClient(args.overhead) if args.overhead else None
    if overhead is not None and overhead.health() is None:
        print("[live_scan] Deckenkamera nicht erreichbar - gt_* bleiben leer")
    snaps: list = []
    bridge = RaspClawsHardwareBridge(host=args.host)
    robot = bridge.robot
    t0 = time.monotonic()
    prev_act = ACTION_STOP
    state = {"turn": 0, "cum": 0.0}
    reason = "done"

    def poll_gui(wait_ms: int = 1) -> None:
        if args.no_gui:
            return
        import cv2

        if (cv2.waitKey(max(1, wait_ms)) & 0xFF) in (27, ord("x")):
            raise Abort

    def wait(sec: float) -> None:
        end = time.monotonic() + sec
        while (rem := end - time.monotonic()) > 0:
            if args.no_gui:
                time.sleep(min(0.05, rem))
            else:
                poll_gui(int(min(50, rem * 1000)))

    def set_head(pan_deg: float, tilt_deg: float) -> None:
        tp, tt = pan_steps_for(pan_deg), tilt_steps_for(tilt_deg)
        if (robot.head_pan_steps, robot.head_tilt_steps) == (tp, tt):
            return
        if tp == 0 and tt == 0:
            robot.look_home()
        else:
            while robot.head_pan_steps > tp:
                robot.look_left()
            while robot.head_pan_steps < tp:
                robot.look_right()
            while robot.head_tilt_steps > tt:
                robot.look_down()
            while robot.head_tilt_steps < tt:
                robot.look_up()
        wait(args.head_dt)

    def snap(act: int, moving: bool, pan_t: float, tilt_t: float, label: str) -> int:
        """Ein Bild aufnehmen; gibt die (geschildete) Aktion zurueck."""
        nonlocal prev_act
        rgb, age = bridge.capture_rgb()
        if overhead is not None:  # nur Messung, geht nirgends in Kopf/Bewegung
            snaps.append(overhead.state(time.time() - float(age or 0.0)))
        fovea, periph = extract_retina_v1(rgb)
        pan, tilt = bridge.head_angles_deg()
        sb, _ = tracker.update(fovea, periph, pan, tilt, prev_action_id=prev_act, frame_age_sec=age)
        sb = int(sb) & 0xF
        act = apply_safety_shield_v1(act, sb) if moving else act
        rec.record_step(fovea, periph, pan, tilt, act, sb, time.monotonic() - t0)
        extra["turn_index"].append(state["turn"])
        extra["turn_cycles_cum"].append(state["cum"])
        extra["moving"].append(bool(moving))
        extra["pan_target_deg"].append(pan_t)
        extra["tilt_target_deg"].append(tilt_t)
        lines = [f"{mode} scan {args.pos_id}  #{len(extra['moving']) - 1}  turn {state['turn']} "
                 f"(cyc {state['cum']:.1f})  t={time.monotonic() - t0:5.1f}s",
                 f"{label}  pan {pan:+.0f} tilt {tilt:+.0f}  safety 0b{sb:04b}  act {ACTION_NAMES[act]}"]
        print(" | ".join(lines), flush=True)
        try:
            import cv2

            raw_frames.append(cv2.cvtColor(cv2.resize(np.ascontiguousarray(rgb), (640, 480)), cv2.COLOR_RGB2BGR))
            hud = _hud_frame(rgb, lines)
            hud_frames.append(hud)
            if not args.no_gui:
                cv2.imshow(WINDOW, hud)
                poll_gui()
        except Abort:
            raise
        except Exception:
            pass
        prev_act = act
        return act

    def move(act: int, cycles: float, label: str) -> None:
        """Bewegung fuer cycles Gangzyklen, alle --dt s ein Bild; stoppt beim Schild."""
        if args.dry_run or cycles <= 0:
            return
        set_head(0.0, 0.0)
        end = time.monotonic() + cycles * args.hold
        started = time.monotonic()
        while time.monotonic() < end:
            tick = time.monotonic()
            a = snap(act, True, 0.0, 0.0, label)
            bridge.apply_action(a)
            if a == ACTION_STOP:
                print(f"[live_scan] Schild: {ACTION_NAMES[act]} gestoppt")
                break
            wait(max(0.0, args.dt - (time.monotonic() - tick)))
        bridge.apply_action(ACTION_STOP)
        if act in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT):
            state["cum"] += (time.monotonic() - started) / args.hold
        wait(args.settle)

    try:
        for i in range(max(1, args.turns)):
            state["turn"] = i
            for pan_t, tilt_t in poses:
                set_head(pan_t, tilt_t)
                for _ in range(args.frames_per_pose):
                    snap(ACTION_STOP, False, pan_t, tilt_t, "pose")
            if args.turns > 0:
                move(turn_act, args.turn_cycles, f"turn {args.turn_dir}")
        if args.walk_cycles > 0:
            state["turn"] = max(1, args.turns)
            move(ACTION_FORWARD, args.walk_cycles, "walk")
        set_head(0.0, 0.0)
    except (Abort, KeyboardInterrupt):
        reason = "manual_stop"
    finally:
        try:
            bridge.apply_action(ACTION_STOP)
        finally:
            bridge.close()
            if not args.no_gui:
                try:
                    import cv2

                    cv2.destroyAllWindows()
                except Exception:
                    pass

    if not extra["moving"]:
        print("[live_scan] keine Bilder aufgenommen")
        return
    npz_path = rec.save(out_dir=args.out_dir, episode_id=ep_id, success=False, termination_reason=reason)
    payload = dict(np.load(npz_path, allow_pickle=False))
    payload.update(
        pos_id=np.asarray(args.pos_id),
        pos_note=np.asarray(args.pos_note),
        heading0_deg=np.asarray(float(args.heading0)),
        light=np.asarray(args.light),
        turn_dir=np.asarray(args.turn_dir),
        turn_index=np.asarray(extra["turn_index"], np.int16),
        turn_cycles_cum=np.asarray(extra["turn_cycles_cum"], np.float32),
        moving=np.asarray(extra["moving"], bool),
        pan_target_deg=np.asarray(extra["pan_target_deg"], np.float32),
        tilt_target_deg=np.asarray(extra["tilt_target_deg"], np.float32),
        dry_run=np.asarray(bool(args.dry_run)),
        hold_sec=np.asarray(float(args.hold)),
    )
    if overhead is not None and snaps:
        n = len(extra["moving"])
        payload.update(overhead_arrays(snaps[:n], extra["tilt_target_deg"][:len(snaps[:n])]),
                       overhead_url=np.asarray(args.overhead), gt_head_tilt_source=np.asarray("commanded"))
        oa_valid = payload["gt_valid"]
        print(f"[live_scan] Deckenkamera: {int(oa_valid.sum())}/{len(oa_valid)} Bilder mit gueltiger Rumpf-Pose")
    np.savez_compressed(npz_path, **payload)
    print(f"[live_scan] episode -> {npz_path}  ({len(extra['moving'])} Bilder, {reason})")

    idx = args.out_dir / "scan_index.csv"
    new = not idx.exists()
    with idx.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["episode", "pos_id", "pos_note", "heading0_deg", "light", "turns", "turn_cycles", "turn_dir",
                        "frames", "turn_cycles_cum", "reason"])
        w.writerow([npz_path.name, args.pos_id, args.pos_note, args.heading0, args.light, args.turns,
                    args.turn_cycles, args.turn_dir, len(extra["moving"]), round(state["cum"], 2), reason])

    for frames, suffix in ((hud_frames, ".mp4"), (raw_frames, "_raw.mp4")):
        if not frames:
            continue
        try:
            import cv2

            mp4 = npz_path.with_name(npz_path.stem + suffix)
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (640, 480))
            for f in frames:
                vw.write(f)
            vw.release()
            print(f"[live_scan] video   -> {mp4}")
        except Exception as exc:  # Video ist Beiwerk
            print(f"[live_scan] video failed: {exc}")


if __name__ == "__main__":
    main()
