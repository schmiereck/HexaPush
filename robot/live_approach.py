"""Beaufsichtigter Anfahrt-Lauf fuer Encoder-Daten: Startpose per Deckenkamera anfahren, dann mit Aufnahme auf ein
Ziel zufahren (geradeaus oder Bogen), optional rueckwaerts wieder weg (Nutzer + NetResearch 2026-12-12).

Warum: Stand-Scans (live_scan.py) haben bei v15 nicht auf fahrende Laeufe uebertragen; gebraucht werden Bilder aus
echter Fahrt, vor allem nahe Tore (< 0.4 m, bekannter Fehler d09 Lauf 7), ferne Tore 0.8-1.3 m und gelb/gruen
in 0.3-1.2 m. Keine FSM, kein Encoder, kein policy_server.

Ablauf eines Laufs (eine Episode `live_approach_<serie>_<run-id>_<zeit>.npz`):
    1  goto     Startpose (x, y, Blickrichtung) mit robot/overhead_goto.goto anfahren (nicht aufgenommen)
    2  approach --act (FORWARD / ARC_LEFT / ARC_RIGHT) fuer hoechstens --cycles Gangzyklen, alle --dt s ein Bild;
                FORWARD haelt per Deckenkamera die Startrichtung (+-6 Grad, kurze ARC-Korrekturen);
                Kopfneigung wechselt alle --tilt-period Zyklen zwischen 0 und -9.93 Grad (Gang laeuft weiter)
    3  back     optional --back-cycles Gangzyklen BACKWARD, ebenso aufgenommen
Die Deckenkamera wird hier zum Steuern benutzt (nur Datenaufnahme; in live_fsm bleibt sie reine Messung). Jede
Phase endet, sobald (vorausschauend, bezogen auf die Rumpfmitte)
    - die Rumpfmitte eine Fahrgrenze erreichen wuerde (|x| <= 0.60, |y| <= 0.27; Bande/Tor davor),
    - eine Dose im Fahrkorridor liegt (Robotersystem: 0.05 hinter bis --corridor vor der Mitte, |y| < 0.16),
    - die Zieldose (--target can:K) naeher als --stop-m an der Rumpfmitte ist,
    - die Pose laenger als --lost-s fehlt, oder der Sicherheits-Schild (Wand nah) vorwaerts stoppt.
Strg+C / ESC stoppt jederzeit; am Ende immer Stopp + Standby.

Gespeichert (npz wie live_scan, plus): series, run_id, run_note, light, start_pose, approach_act, target,
phase (0 approach, 1 back), tilt_target_deg, stop_reason_*; Deckenkamera als gt_*; Video (.mp4); approach_index.csv.

Aufruf (ProveNet-venv; Orakel laeuft: robot/overhead_oracle.py --serve --port 5560):
    ...python.exe robot/live_approach.py --series d11 --run-id B_far_mid --start=-0.45,0,B --act forward \
        --cycles 30 --back-cycles 8 --target B --overhead http://127.0.0.1:5560
Startwert mit "=" anhaengen, wenn x negativ ist (--start=-0.45,0,B). Startrichtung: Grad (0 = +x = auf Tor B), A/B (auf die Tormitte), oder A+30 / B-20 (Tormitte plus Versatz in Grad).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.overhead_goto import LIMIT_X, LIMIT_Y, face_yaw
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    ACTION_FORWARD,
    ACTION_NAMES,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
)

ACTS = {"forward": ACTION_FORWARD, "arc_left": ACTION_ARC_LEFT, "arc_right": ACTION_ARC_RIGHT}
STEP_M = {ACTION_FORWARD: 0.030, ACTION_ARC_LEFT: 0.022, ACTION_ARC_RIGHT: 0.022, ACTION_BACKWARD: -0.029}
WINDOW = "HexaPush live approach (ESC/x = Stop)"


@dataclass
class StopConfig:
    lookahead_cycles: float = 1.5   # Weg bis zur naechsten Messung + Nachlauf des Gangs
    corridor: float = 0.25          # Dose bis so weit vor (bzw. hinter) der Rumpfmitte blockiert
    half_width: float = 0.16        # Beine ~0.12 + Dosenradius ~0.033
    stop_m: float = 0.25            # Zieldose: Lauf endet, wenn sie so nah an der Rumpfmitte ist


def parse_start(s: str) -> tuple[float, float, float]:
    """'x,y,yaw' mit yaw in Grad, 'A'/'B' oder 'A+30'/'B-20' -> (x, y, yaw Grad)."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--start braucht x,y,richtung: {s!r}")
    x, y, h = float(parts[0]), float(parts[1]), parts[2]
    if h[:1].upper() in ("A", "B"):
        off = float(h[1:]) if len(h) > 1 else 0.0
        yaw = face_yaw(h[0], (x, y)) + off
    else:
        yaw = float(h)
    return x, y, (yaw + 180.0) % 360.0 - 180.0


def parse_target(s: str) -> tuple[str, int | None]:
    """'A' / 'B' (Tor) / 'can:K' / 'none'."""
    s = s.strip()
    if s.upper() in ("A", "B"):
        return s.upper(), None
    if s.lower().startswith("can:"):
        k = int(s[4:])
        if not 0 <= k <= 3:
            raise ValueError(f"Dose 0..3, nicht {k}")
        return "can", k
    if s.lower() == "none":
        return "none", None
    raise ValueError(f"--target: {s!r}")


def to_robot(pose: tuple[float, float, float], p: tuple[float, float]) -> tuple[float, float]:
    """Tischpunkt -> Robotersystem (x vorne, y links); pose = (x, y, yaw rad)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = p[0] - pose[0], p[1] - pose[1]
    return c * dx + s * dy, -s * dx + c * dy


def stop_reason(pose, cans, act: int, target_can: int | None, cfg: StopConfig = StopConfig()) -> str | None:
    """Grund, die laufende Bewegung jetzt zu beenden, sonst None. pose = (x, y, yaw rad) oder None (Ausfall wird vom
    Aufrufer ueber die Zeit gezaehlt); cans = 4 x (x, y) oder None."""
    step = STEP_M.get(int(act), 0.0)
    ahead = step * cfg.lookahead_cycles
    ax = pose[0] + ahead * math.cos(pose[2])
    ay = pose[1] + ahead * math.sin(pose[2])
    if abs(ax) > LIMIT_X or abs(ay) > LIMIT_Y:
        return "limit"
    fwd = step >= 0.0
    for k, c in enumerate(cans or []):
        if c is None:
            continue
        rx, ry = to_robot(pose, c)
        if k == target_can:
            if fwd and math.hypot(rx, ry) < cfg.stop_m:     # backing away from it is fine
                return "target_reached"
            continue
        if abs(ry) < cfg.half_width and ((-0.05 < rx < cfg.corridor) if fwd else (-cfg.corridor < rx < 0.05)):
            return f"can_{k}_in_corridor"
    return None


def steer(act: int, yaw_ref_deg: float | None, yaw_rad: float, band_deg: float = 6.0) -> int:
    """FORWARD haelt die Startrichtung (der Gang dreht live -1.3 Grad je Zyklus nach rechts): Abweichung > band ->
    ARC_LEFT / ARC_RIGHT bis zurueck. Andere Aktionen und yaw_ref None bleiben unveraendert."""
    if act != ACTION_FORWARD or yaw_ref_deg is None:
        return act
    err = (yaw_ref_deg - math.degrees(yaw_rad) + 180.0) % 360.0 - 180.0
    if err > band_deg:
        return ACTION_ARC_LEFT
    if err < -band_deg:
        return ACTION_ARC_RIGHT
    return act


def tilt_at(cycles_walked: float, period: float, first: float = 0.0) -> float:
    """Kopfneigung (0 oder -9.93 als -10) im Wechsel alle `period` Gangzyklen; period <= 0: immer `first`."""
    if period <= 0:
        return first
    other = -10.0 if first == 0.0 else 0.0
    return first if int(cycles_walked // period) % 2 == 0 else other


def _state_pose(s: dict | None):
    """(pose (x, y, yaw rad) | None, cans 4 x (x, y) | None) aus /state; Pose nur bei gt_valid."""
    if not s:
        return None, None
    pose = tuple(s["robot_xy_yaw"]) if (s.get("gt_valid") and s.get("robot_xy_yaw") is not None) else None
    cans = [tuple(p) if (p is not None and v) else None
            for p, v in zip(s.get("cans_xy") or [None] * 4, s.get("cans_valid") or [False] * 4)]
    return pose, cans


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", required=True, help="Serien-Tag, z. B. d11 (neue Deckenkalibrierung ab d09)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--light", default="lamp_on", help="z. B. lamp_on, daylight, lamp_left")
    ap.add_argument("--start", required=True, help="x,y,richtung (Grad | A | B | A+30 | B-20)")
    ap.add_argument("--no-goto", action="store_true", help="Startpose nicht anfahren (Roboter steht schon)")
    ap.add_argument("--start-tol-cm", type=float, default=6.0,
                    help="Startpose: Ortstoleranz (d11 Lauf 2: mit 3 cm pendelte goto 60 Pulse lang um den Punkt)")
    ap.add_argument("--act", choices=sorted(ACTS), default="forward")
    ap.add_argument("--cycles", type=float, default=30.0, help="hoechstens so viele Gangzyklen Anfahrt")
    ap.add_argument("--back-cycles", type=float, default=0.0, help="danach so viele Gangzyklen rueckwaerts")
    ap.add_argument("--no-hold-heading", action="store_true",
                    help="forward ohne Richtungshalten (sonst per Deckenkamera auf Startrichtung +-6 Grad)")
    ap.add_argument("--target", default="none", help="A | B | can:K | none (can:K endet bei --stop-m)")
    ap.add_argument("--stop-m", type=float, default=0.25)
    ap.add_argument("--tilt-period", type=float, default=3.0, help="Gangzyklen je Kopfneigung (0 = fest --tilt0)")
    ap.add_argument("--tilt0", type=float, default=0.0, choices=[0.0, -10.0])
    ap.add_argument("--hold", type=float, default=1.0, help="Dauer eines Gangzyklus in s (wie live_fsm)")
    ap.add_argument("--dt", type=float, default=0.25, help="Bildabstand in s")
    ap.add_argument("--lost-s", type=float, default=1.5, help="Pose so lange weg -> Phase endet")
    ap.add_argument("--settle", type=float, default=0.8)
    ap.add_argument("--host", default="192.168.2.126")
    ap.add_argument("--overhead", default="http://127.0.0.1:5560")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "data" / "episodes" / "live_approach")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    start = parse_start(args.start)
    tgt_kind, tgt_can = parse_target(args.target)
    if not (abs(start[0]) <= LIMIT_X and abs(start[1]) <= LIMIT_Y):
        ap.error(f"Startpose {start} ausserhalb der Fahrgrenzen")
    act0 = ACTS[args.act]

    from robot.episode_io import EpisodeRecorder
    from robot.live_fsm import _hud_frame
    from robot.overhead_client import DeferredStates, OverheadClient, to_arrays as overhead_arrays
    from robot.overhead_goto import GotoConfig, goto
    from robot.s0_runner import RaspClawsHardwareBridge
    from sim.retina import extract_retina_v1
    from sim.safety_detector import SafetyTrackerV2, apply_safety_shield_v1

    oh = OverheadClient(args.overhead, timeout=0.5)
    if oh.health() is None:
        sys.exit("[approach] Deckenkamera nicht erreichbar - ohne sie keine Fahrgrenzen, Abbruch")

    ep_id = f"live_approach_{args.series}_{args.run_id}_{int(time.time())}"
    rec = EpisodeRecorder(task_id=0, source="real_approach")
    tracker = SafetyTrackerV2()
    extra: dict[str, list] = {"phase": [], "tilt_target_deg": [], "cycles_walked": []}
    gt = DeferredStates(oh)        # GT erst abfragen, wenn das passende Deckenbild verarbeitet ist
    hud_frames: list[np.ndarray] = []
    raw_frames: list[np.ndarray] = []
    stops: dict[str, str] = {}
    goto_res: dict = {"ok": None, "reason": "skipped"}

    bridge = RaspClawsHardwareBridge(host=args.host)
    robot = bridge.robot
    t0 = time.monotonic()
    prev_act = ACTION_STOP

    class Abort(Exception):
        pass

    def wait(sec: float) -> None:
        end = time.monotonic() + sec
        while (rem := end - time.monotonic()) > 0:
            if args.no_gui:
                time.sleep(min(0.05, rem))
            else:
                import cv2

                if (cv2.waitKey(max(1, int(min(50, rem * 1000)))) & 0xFF) in (27, ord("x")):
                    raise Abort

    def set_tilt(tilt: float) -> None:
        want = -2 if tilt <= -5.0 else 0
        while robot.head_tilt_steps > want:
            robot.look_down()
        while robot.head_tilt_steps < want:
            robot.look_up()

    def phase_run(act: int, max_cycles: float, phase: int, label: str) -> str:
        nonlocal prev_act
        walked, lost_since, reason = 0.0, None, "cycles_done"
        yaw_ref = None
        if not args.no_hold_heading:
            p0, _ = _state_pose(oh.state())
            yaw_ref = math.degrees(p0[2]) if p0 is not None else None
        start_t = time.monotonic()
        set_tilt(tilt_at(0.0, args.tilt_period, args.tilt0))
        wait(0.4)
        while walked < max_cycles:
            tick = time.monotonic()
            tilt_t = tilt_at(walked, args.tilt_period, args.tilt0)
            set_tilt(tilt_t)
            rgb, age = bridge.capture_rgb()
            gt.add(time.time() - float(age or 0.0))
            pose, cans = _state_pose(oh.state())     # aktuelle Pose fuer die Entscheidung
            fovea, periph = extract_retina_v1(rgb)
            pan, tilt = bridge.head_angles_deg()
            sb, _ = tracker.update(fovea, periph, pan, tilt, prev_action_id=prev_act, frame_age_sec=age)
            sb = int(sb) & 0xF
            why = None
            if pose is None:
                lost_since = lost_since or time.monotonic()
                if time.monotonic() - lost_since > args.lost_s:
                    why = "no_pose"
            else:
                lost_since = None
                why = stop_reason(pose, cans, act, tgt_can, StopConfig(stop_m=args.stop_m))
            a_cmd = act if pose is None else steer(act, yaw_ref, pose[2])
            a = ACTION_STOP if why else apply_safety_shield_v1(a_cmd, sb)
            if a == ACTION_STOP and why is None:
                why = "shield"
            rec.record_step(fovea, periph, pan, tilt, a, sb, time.monotonic() - t0)
            extra["phase"].append(phase)
            extra["tilt_target_deg"].append(tilt_t)
            extra["cycles_walked"].append(walked)
            lines = [f"approach {args.series}/{args.run_id}  #{len(extra['phase']) - 1}  {label}  "
                     f"cyc {walked:4.1f}/{max_cycles:.0f}  t={time.monotonic() - t0:5.1f}s",
                     f"pan {pan:+.0f} tilt {tilt:+.0f}  safety 0b{sb:04b}  act {ACTION_NAMES[a]}"
                     + (f"  STOP {why}" if why else "")]
            print(" | ".join(lines), flush=True)
            try:
                import cv2

                raw_frames.append(cv2.cvtColor(cv2.resize(np.ascontiguousarray(rgb), (640, 480)), cv2.COLOR_RGB2BGR))
                hud = _hud_frame(rgb, lines)
                hud_frames.append(hud)
                if not args.no_gui:
                    cv2.imshow(WINDOW, hud)
            except Exception:
                pass
            bridge.apply_action(a)
            prev_act = a
            if why:
                reason = why
                break
            wait(max(0.0, args.dt - (time.monotonic() - tick)))
            walked = (time.monotonic() - start_t) / args.hold
        bridge.apply_action(ACTION_STOP)
        prev_act = ACTION_STOP
        wait(args.settle)
        return reason

    reason = "done"
    try:
        if not args.no_goto:
            print(f"[approach] goto Start ({start[0]:+.2f},{start[1]:+.2f},{start[2]:+.0f})")
            robot.look_home()
            for attempt in range(3):
                goto_res = goto(bridge, oh, start, GotoConfig(tol_m=args.start_tol_cm / 100.0), can_clear=0.15)
                if goto_res.get("reason") != "no_pose" or attempt == 2:
                    break
                # d11/d12: in some headings (x ~ 0.3, facing ~ -60..-90 deg) all markers vanish from the overhead
                # view; turning on the spot is safe and brings them back
                turn = ACTION_TURN_LEFT if attempt == 0 else ACTION_TURN_RIGHT
                print(f"[approach] Pose verloren - drehe {ACTION_NAMES[turn]} und versuche es erneut")
                bridge.apply_action(turn)
                wait(1.5 * args.hold * (1 if attempt == 0 else 2))
                bridge.apply_action(ACTION_STOP)
                wait(args.settle)
            print(f"[approach] goto -> {goto_res}")
            if not goto_res.get("ok"):
                reason = f"goto_{goto_res.get('reason')}"
        if reason == "done":
            stops["approach"] = phase_run(act0, args.cycles, 0, args.act)
            if args.back_cycles > 0:
                stops["back"] = phase_run(ACTION_BACKWARD, args.back_cycles, 1, "backward")
        robot.look_home()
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

    print(f"[approach] Ende: {reason}  Phasen {stops}")
    if not extra["phase"]:
        print("[approach] keine Bilder aufgenommen")
        sys.exit(1 if reason != "done" else 0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = rec.save(out_dir=args.out_dir, episode_id=ep_id, success=False, termination_reason=reason)
    payload = dict(np.load(npz_path, allow_pickle=False))
    n = len(extra["phase"])
    payload.update(
        series=np.asarray(args.series), run_id=np.asarray(args.run_id), run_note=np.asarray(args.note),
        light=np.asarray(args.light), start_pose=np.asarray(start, np.float32), approach_act=np.asarray(args.act),
        target=np.asarray(args.target), phase=np.asarray(extra["phase"], np.int8),
        tilt_target_deg=np.asarray(extra["tilt_target_deg"], np.float32),
        cycles_walked=np.asarray(extra["cycles_walked"], np.float32),
        stop_reason_approach=np.asarray(stops.get("approach", "")), stop_reason_back=np.asarray(stops.get("back", "")),
        goto_reason=np.asarray(str(goto_res.get("reason"))), hold_sec=np.asarray(float(args.hold)),
    )
    snaps = gt.finish()
    payload.update(overhead_arrays(snaps[:n], extra["tilt_target_deg"][:n]), overhead_url=np.asarray(args.overhead),
                   gt_head_tilt_source=np.asarray("commanded"))
    np.savez_compressed(npz_path, **payload)
    gv = payload["gt_valid"]
    print(f"[approach] episode -> {npz_path}  ({n} Bilder, GT {int(gv.sum())}/{n}, {reason})")

    idx = args.out_dir / "approach_index.csv"
    new = not idx.exists()
    with idx.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["episode", "series", "run_id", "note", "light", "start", "act", "target", "frames", "gt_valid",
                        "stop_approach", "stop_back", "reason"])
        w.writerow([npz_path.name, args.series, args.run_id, args.note, args.light, args.start, args.act, args.target,
                    n, int(gv.sum()), stops.get("approach", ""), stops.get("back", ""), reason])

    for frames, suffix in ((hud_frames, ".mp4"), (raw_frames, "_raw.mp4")):
        try:
            import cv2

            mp4 = npz_path.with_name(npz_path.stem + suffix)
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (640, 480))
            for f in frames:
                vw.write(f)
            vw.release()
        except Exception as exc:  # Video ist Beiwerk
            print(f"[approach] video failed: {exc}")
    sys.exit(0 if reason == "done" else 1)


if __name__ == "__main__":
    main()
