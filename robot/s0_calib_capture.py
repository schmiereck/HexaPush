"""Gefuehrter S0-Rohbild-Kalibriersammler (`640x480 RGB` -> `.npz`) fuer MuJoCo- und Detektor-Abgleich."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.s0_runner import connect_raspclaws_with_retry
from sim.retina import CANONICAL_H, CANONICAL_W, bgr_to_rgb, extract_retina_v1
from sim.safety_detector import compute_safety_bits_v1


@dataclass(frozen=True)
class CalibShotSpec:
    label: str
    prompt: str


DEFAULT_CALIB_SHOTS: tuple[CalibShotSpec, ...] = (
    CalibShotSpec("can_in_pusher", "Dose direkt im Draht-Schieber (Zange) mittig"),
    CalibShotSpec("can_20cm", "Dose ca. 20 cm vor den Drahtspitzen, mittig"),
    CalibShotSpec("can_40cm", "Dose ca. 40 cm vor den Drahtspitzen, mittig"),
    CalibShotSpec("can_60cm", "Dose ca. 60 cm vor den Drahtspitzen, mittig"),
    CalibShotSpec("rail_5cm", "Bande ca. 5 cm vor den Drahtspitzen, frontal"),
    CalibShotSpec("rail_15cm", "Bande ca. 15 cm vor den Drahtspitzen, frontal"),
    CalibShotSpec("empty_table", "Freier Tisch / Uebersicht ohne Dose nah"),
)

# Gemessene reale Hardware-Metadaten (SPEC v0.1.2)
HARDWARE_METADATA: dict[str, float] = {
    "robot_length_m": 0.17,
    "robot_width_legs_m": 0.22,
    "robot_width_body_m": 0.11,
    "pusher_protrusion_m": 0.09,
    "pusher_rear_width_m": 0.08,
    "pusher_front_width_m": 0.10,
    "camera_height_m": 0.13,
    "camera_behind_front_m": 0.05,
    "camera_ahead_center_m": 0.035,
    "camera_home_tilt_deg": 0.0,
    "rail_height_m": 0.045,
}


def save_calib_npz(
    out_path: Path,
    frames_rgb: list[np.ndarray],
    labels: list[str],
    pan_degs: list[float],
    tilt_degs: list[float],
    source: str,
) -> Path:
    """Speichert unbeschnittene `640x480 RGB`-Rohbilder + Retina + Hardware-Metadaten als `.npz`."""
    if not frames_rgb:
        raise ValueError("No calibration frames captured")

    rgb_arr = np.stack([np.asarray(f, dtype=np.uint8) for f in frames_rgb], axis=0)
    foveas: list[np.ndarray] = []
    periphs: list[np.ndarray] = []
    sbits: list[int] = []
    for idx, rgb in enumerate(rgb_arr):
        fov, per = extract_retina_v1(rgb)
        sb, _ = compute_safety_bits_v1(fov, per, float(pan_degs[idx]), float(tilt_degs[idx]), frame_age_sec=0.0)
        foveas.append(fov)
        periphs.append(per)
        sbits.append(sb)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "rgb_640x480": rgb_arr,
        "fovea_rgb": np.stack(foveas, axis=0).astype(np.uint8),
        "periph_rgb": np.stack(periphs, axis=0).astype(np.uint8),
        "labels": np.asarray(labels),
        "head_pan_deg": np.asarray(pan_degs, dtype=np.float32),
        "head_tilt_deg": np.asarray(tilt_degs, dtype=np.float32),
        "safety_bits": np.asarray(sbits, dtype=np.uint8),
        "source": np.asarray(str(source)),
    }
    for k, v in HARDWARE_METADATA.items():
        payload[k] = np.asarray(float(v), dtype=np.float32)

    np.savez_compressed(out, **payload)
    return out


def run_mock_calib_capture(out_path: Path) -> Path:
    """Erzeugt deterministischen Offline-Testdatensatz (7 Bilder 640x480 RGB) fuer Unit-Tests."""
    frames: list[np.ndarray] = []
    labels: list[str] = []
    pans: list[float] = []
    tilts: list[float] = []
    for i, shot in enumerate(DEFAULT_CALIB_SHOTS):
        img = np.full((CANONICAL_H, CANONICAL_W, 3), 165, dtype=np.uint8)
        img[:210, :, :] = [60, 64, 72]
        if shot.label.startswith("can_"):
            size_h = max(36, 170 - i * 32)
            size_w = max(24, 110 - i * 20)
            y1 = min(CANONICAL_H - 10, 260 + (3 - min(i, 3)) * 65)
            y0 = max(20, y1 - size_h)
            x0 = CANONICAL_W // 2 - size_w // 2
            img[y0:y1, x0 : x0 + size_w] = [220, 35, 35]
        elif shot.label.startswith("rail_"):
            y0, y1 = (170, 350) if shot.label == "rail_5cm" else (195, 285)
            img[y0:y1, :] = [218, 220, 224]
        frames.append(img)
        labels.append(shot.label)
        pans.append(0.0)
        tilts.append(0.0)
    return save_calib_npz(out_path, frames, labels, pans, tilts, source="mock_calib")


def run_live_calib_capture(
    host: str,
    provenet_root: Path,
    out_path: Path,
    save_png: bool = False,
    connect_retries: int = 12,
    retry_delay_sec: float = 2.0,
) -> Path | None:
    """Verbindet sich mit RaspClaws (Beine im sicheren Standby, Kopf waagerecht Home) fuer Roh-Schnappschuesse."""
    import cv2

    frames: list[np.ndarray] = []
    labels: list[str] = []
    pans: list[float] = []
    tilts: list[float] = []

    robot, _, _ = connect_raspclaws_with_retry(
        host=host,
        provenet_root=provenet_root,
        retries=connect_retries,
        retry_delay_sec=retry_delay_sec,
        standby_on_close=True,
    )
    win = "HexaPush Calib 640x480"
    try:
        # Einmal wecken -> Kopf exakt waagerecht Home -> Beine wieder sicher in Standby legen
        if robot.wakeup(wait_timeout=2.0) is None:
            time.sleep(0.5)
            robot.wakeup(wait_timeout=2.0)
        robot.look_home()
        time.sleep(0.35)
        robot.standby(wait_timeout=1.5)
        robot.camera_resume(wait_timeout=2.0)

        # Kurzes Warten auf ersten Frame
        deadline = time.monotonic() + 2.5
        last_rgb: np.ndarray | None = None
        while time.monotonic() < deadline:
            bgr = robot.capture_bgr(timeout_ms=250)
            if bgr is not None:
                last_rgb = bgr_to_rgb(bgr)
                break

        shot_idx = 0
        while shot_idx < len(DEFAULT_CALIB_SHOTS):
            shot = DEFAULT_CALIB_SHOTS[shot_idx]
            bgr = robot.capture_bgr(timeout_ms=150)
            if bgr is not None:
                last_rgb = bgr_to_rgb(bgr)
            if last_rgb is None:
                continue

            vis = last_rgb[:, :, ::-1].copy()
            h, w = vis.shape[:2]
            cv2.line(vis, (w // 2 - 18, h // 2), (w // 2 + 18, h // 2), (0, 255, 255), 1)
            cv2.line(vis, (w // 2, h // 2 - 18), (w // 2, h // 2 + 18), (0, 255, 255), 1)
            cv2.rectangle(vis, (0, 0), (w, 56), (25, 25, 25), -1)
            cv2.rectangle(vis, (0, h - 32), (w, h), (25, 25, 25), -1)
            cv2.putText(
                vis,
                f"[{shot_idx + 1}/{len(DEFAULT_CALIB_SHOTS)}] {shot.label}: {shot.prompt}",
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "LEERTASTE / ENTER = Foto | S = Ueberspringen | ESC = Speichern & Ende",
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (170, 220, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF

            if key in (32, 13):  # SPACE or ENTER
                frames.append(last_rgb.copy())
                labels.append(shot.label)
                pans.append(0.0)
                tilts.append(0.0)
                if save_png:
                    png_dir = out_path.parent
                    png_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(png_dir / f"{out_path.stem}_{shot_idx + 1}_{shot.label}.png"), last_rgb[:, :, ::-1])
                print(f"[calib {shot_idx + 1}/{len(DEFAULT_CALIB_SHOTS)}] Captured '{shot.label}' ({last_rgb.shape})")
                shot_idx += 1
            elif key == ord("s"):
                print(f"[calib] Skipped '{shot.label}'")
                shot_idx += 1
            elif key == 27:  # ESC
                break
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        robot.close()

    if not frames:
        print("[calib] Keine Bilder aufgenommen.")
        return None
    saved = save_calib_npz(out_path, frames, labels, pans, tilts, source="real_calib")
    print(f"[calib] Gespeichert: {saved} ({len(frames)} Rohbilder 640x480 RGB)")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="HexaPush S0 Kalibrier-Schnappschuesse (640x480 RGB -> NPZ)")
    parser.add_argument("--host", type=str, default="192.168.2.126")
    parser.add_argument("--provenet-root", type=Path, default=Path(r"C:\Users\thomas\Projekte\ProveNet"))
    parser.add_argument("--connect-retries", type=int, default=12)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=HEXAPUSH_ROOT / "data" / "calib" / f"calib_raw_640x480_{int(time.time())}.npz",
    )
    parser.add_argument("--save-png", action="store_true", help="Speichert zusaetzlich Kontroll-PNGs")
    parser.add_argument("--mock", action="store_true", help="Erzeugt Test-Kalibrierdatei ohne Roboter")
    args = parser.parse_args()

    if args.mock:
        saved = run_mock_calib_capture(args.out)
        print(f"[mock calib] Saved -> {saved}")
        return
    run_live_calib_capture(
        host=args.host,
        provenet_root=args.provenet_root,
        out_path=args.out,
        save_png=args.save_png,
        connect_retries=args.connect_retries,
        retry_delay_sec=args.retry_delay,
    )


if __name__ == "__main__":
    main()
