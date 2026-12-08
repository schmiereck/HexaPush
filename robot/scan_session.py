"""Aufnahme-Ablauf fuer die Encoder-Zusatzbilder (Wunsch NetResearch 2026-12-08): Positionen vor Tor B und A.

Je Position: robot/overhead_goto.py faehrt den Roboter per Deckenkamera hin (Blick auf die Tormitte), dann nimmt
robot/live_scan.py am Platz Bilder mit Kopf geradeaus und +-22.5 Grad (Pan-Raster 7.5 Grad) auf, mit Deckenkamera-
Wahrheit je Bild (--overhead). Ein Durchgang = ein Licht (--light, z. B. lamp_on / dark); der Nutzer schaltet das
Licht zwischen den Durchgaengen. Schlaegt das Anfahren fehl, endet der Ablauf (Nutzer fragen, nicht weiterfahren).

Positionen (Rumpfmitte, Tisch 1.50 x 0.80 m, Fahrgrenze |x| <= 0.60, |y| <= 0.27):
    B Mittellinie: 0.55 0.65 0.75 0.85 0.95 1.05 m vor B (x = 0.75 - d)
    B seitlich:    y = +-0.15, +-0.22 bei 0.65 0.85 1.00 m vor B
    A Mittellinie: 0.35 0.45 0.55 m vor A (x = -0.75 + d), Blick auf A
    A seitlich:    y = +-0.15 bei denselben Abstaenden
Reihenfolge: erst alle B-, dann alle A-Positionen, je Gruppe die naechste offene Position (kurze Wege). --skip-done ueberspringt Positionen, die fuer
dieses Licht schon in data/episodes/live_scan/scan_index.csv stehen (Fortsetzen nach Abbruch).

Aufruf (ProveNet-venv, Orakel laeuft):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/scan_session.py --light lamp_on
    ... --list   (nur Positionen und Reihenfolge zeigen, Roboter bewegt sich nicht)
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.overhead_goto import in_bounds

PANS = "-22.5,0,22.5"


def positions() -> list[dict]:
    out = []
    for d in (0.55, 0.65, 0.75, 0.85, 0.95, 1.05):
        out.append({"id": f"B{int(d * 100):03d}_y+00", "x": round(0.75 - d, 3), "y": 0.0, "face": "B", "d": d})
    for d in (0.65, 0.85, 1.00):
        for y in (0.15, -0.15, 0.22, -0.22):
            out.append({"id": f"B{int(round(d * 100)):03d}_y{int(round(y * 100)):+03d}", "x": round(0.75 - d, 3),
                        "y": y, "face": "B", "d": d})
    for d in (0.35, 0.45, 0.55):
        for y in (0.0, 0.15, -0.15):
            out.append({"id": f"A{int(round(d * 100)):03d}_y{int(round(y * 100)):+03d}", "x": round(-0.75 + d, 3),
                        "y": y, "face": "A", "d": d})
    return out


def order(pos: list[dict], start: tuple[float, float]) -> list[dict]:
    """Erst alle Positionen mit Blick auf B, dann A (nur einmal umdrehen); je Gruppe naechster Nachbar ab start."""
    out, cur = [], start
    for face in ("B", "A"):
        rest = [p for p in pos if p["face"] == face]
        while rest:
            nxt = min(rest, key=lambda p: math.hypot(p["x"] - cur[0], p["y"] - cur[1]))
            out.append(nxt)
            rest.remove(nxt)
            cur = (nxt["x"], nxt["y"])
    return out


def done_ids(index_csv: Path, light: str) -> set[str]:
    if not index_csv.exists():
        return set()
    with index_csv.open(encoding="utf-8") as fh:
        return {r["pos_id"] for r in csv.DictReader(fh) if r.get("light") == light and r.get("reason") == "done"}


def commands(p: dict, light: str, py: str, overhead: str, frames: int) -> tuple[list[str], list[str]]:
    goto = [py, str(HEXAPUSH_ROOT / "robot" / "overhead_goto.py"), f"--to={p['x']},{p['y']}", "--face", p["face"],
            "--overhead", overhead]
    note = f"{p['d']:.2f} m vor {p['face']}, y {p['y']:+.2f}, Blick auf Tormitte {p['face']}"
    scan = [py, str(HEXAPUSH_ROOT / "robot" / "live_scan.py"), "--pos-id", f"goal{p['id']}_{light}",
            "--pos-note", note, "--heading0", "0" if p["face"] == "B" else "180", "--light", light, "--turns", "0",
            f"--pans={PANS}", "--tilts=0", "--frames-per-pose", str(frames), "--no-gui", "--overhead", overhead]
    return goto, scan


def main(argv: list[str] | None = None, run=subprocess.call, start_pose=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--light", required=True, help="Licht dieses Durchgangs, z. B. lamp_on oder dark")
    ap.add_argument("--frames-per-pose", type=int, default=2)
    ap.add_argument("--only", default="", help="nur diese Positions-Ids (Komma), z. B. B085_y+00,A045_y+15")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--list", action="store_true", help="nur anzeigen, nichts bewegen")
    ap.add_argument("--overhead", default="http://127.0.0.1:5560")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    pos = positions()
    assert all(in_bounds(p["x"], p["y"]) for p in pos)
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        pos = [p for p in pos if p["id"] in want]
    if args.skip_done:
        done = done_ids(HEXAPUSH_ROOT / "data" / "episodes" / "live_scan" / "scan_index.csv", args.light)
        pos = [p for p in pos if f"goal{p['id']}_{args.light}" not in done]
    if start_pose is None and not args.list:
        from robot.overhead_client import OverheadClient

        s = OverheadClient(args.overhead, timeout=1.0).state()
        start_pose = tuple(s["robot_xy_yaw"][:2]) if s and s.get("robot_xy_yaw") else (0.0, 0.0)
    seq = order(pos, start_pose or (0.0, 0.0))
    print(f"[session] {args.light}: {len(seq)} Positionen")
    for i, p in enumerate(seq):
        print(f"  {i + 1:2d}. {p['id']}  ({p['x']:+.2f},{p['y']:+.2f})  Blick {p['face']}")
    if args.list:
        return 0
    for i, p in enumerate(seq):
        goto, scan = commands(p, args.light, args.python, args.overhead, args.frames_per_pose)
        print(f"[session] {i + 1}/{len(seq)} {p['id']}: anfahren", flush=True)
        if run(goto, cwd=str(HEXAPUSH_ROOT)) != 0:
            print(f"[session] Anfahren von {p['id']} fehlgeschlagen - Ende (fortsetzen mit --skip-done)")
            return 1
        print(f"[session] {i + 1}/{len(seq)} {p['id']}: Aufnahme", flush=True)
        if run(scan, cwd=str(HEXAPUSH_ROOT)) != 0:
            print(f"[session] Aufnahme an {p['id']} fehlgeschlagen - Ende (fortsetzen mit --skip-done)")
            return 1
    print(f"[session] {args.light}: alle {len(seq)} Positionen aufgenommen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
