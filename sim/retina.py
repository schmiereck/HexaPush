"""Verbindliche Referenz-Retina (`retina_v1`) fuer `sim/` und `robot/` (reines NumPy, strikt RGB).

Spezifikation (gemaess `spec/SPEC.md` v0.1.1):
- Eingabe: `rgb_frame` als `uint8` (oder konvertierbar nach `uint8`) mit Shape `(H, W, 3)` in RGB.
- Fester Fixpunkt: exakt die Bildmitte `(W/2, H/2)` (Steuerung ausschliesslich ueber Pan/Tilt).
- Fovea (`uint8[3, 48, 48]`):
  - Innerer `32x32`-Kern (`|u| <= 16` Zellen) deckt exakt das zentrale `192x192 px`-Feld
    bei kanonischem `640x480`-Bild ab (`6 x 6 px` je Zelle, proportional skaliert bei anderen H/W).
  - Aeusserer Ring (`16 < |u| <= 24`, 8 Zellen je Seite) dehnt sich C1-stetig quadratisch bis exakt
    zum jeweiligen Bildrand (`0` bzw. `W`, `H`).
- Peripherie (`uint8[3, 16, 16]`): Exaktes `16x16`-Flaechenmittel ueber das gesamte Bild.
- Abtastung: Exakte 2D-Integralbild-Boxfilter (`cumsum` in `int64`) mit Cache pro `(H, W)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


RETINA_SPEC_VERSION = "retina_v1"
CANONICAL_H = 480
CANONICAL_W = 640
FOVEA_SIZE = 48
PERIPH_SIZE = 16
FOVEA_CORE_HALF_CELLS = 16.0
FOVEA_OUTER_CELLS = 8.0
FOVEA_CORE_PX_PER_CELL = 6.0  # -> 32 * 6 = 192 px zentraler Schaerfekern bei 640x480


@dataclass(frozen=True)
class _GridSpec:
    fov_x0: np.ndarray
    fov_x1: np.ndarray
    fov_y0: np.ndarray
    fov_y1: np.ndarray
    fov_area: np.ndarray
    per_x0: np.ndarray
    per_x1: np.ndarray
    per_y0: np.ndarray
    per_y1: np.ndarray
    per_area: np.ndarray


_GRID_CACHE: dict[tuple[int, int], _GridSpec] = {}


def bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """Konvertiert OpenCV-BGR (oder Graustufen) strikt nach `uint8` RGB `(H, W, 3)`."""
    arr = np.asarray(frame_bgr)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2).astype(np.uint8, copy=False)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return np.ascontiguousarray(arr[:, :, 2::-1], dtype=np.uint8)
    raise ValueError(f"Expected 2D or 3-channel BGR image, got shape {arr.shape}")


def _warp_axis_bounds(img_dim: int, canonical_dim: int, n_cells: int = FOVEA_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Berechnet lueckenlose `[start, end)`-Pixelgrenzen entlang einer Achse."""
    half_img = float(img_dim) * 0.5
    core_px = min(half_img * 0.90, FOVEA_CORE_HALF_CELLS * FOVEA_CORE_PX_PER_CELL * (float(img_dim) / float(canonical_dim)))
    core_step = core_px / FOVEA_CORE_HALF_CELLS
    outer_span = max(0.0, half_img - core_px)
    # Quadratische Ring-Koeffizienten passend zu `core_step` am Übergang `|u| = 16`
    b_quad = max(0.0, (outer_span - core_step * FOVEA_OUTER_CELLS) / (FOVEA_OUTER_CELLS ** 2))
    lin_step = min(core_step, outer_span / FOVEA_OUTER_CELLS)

    half_cells = n_cells * 0.5
    u_edges = np.arange(n_cells + 1, dtype=np.float64) - half_cells  # [-24 .. +24]
    abs_u = np.abs(u_edges)
    sgn_u = np.sign(u_edges)

    pos = np.empty_like(u_edges)
    inner = abs_u <= FOVEA_CORE_HALF_CELLS
    pos[inner] = sgn_u[inner] * (abs_u[inner] * core_step)
    d = abs_u[~inner] - FOVEA_CORE_HALF_CELLS
    pos[~inner] = sgn_u[~inner] * (core_px + lin_step * d + b_quad * (d ** 2))

    edges_px = np.clip(np.round(half_img + pos).astype(np.int64), 0, img_dim)
    edges_px[0] = 0
    edges_px[-1] = img_dim

    starts = edges_px[:-1].copy()
    ends = edges_px[1:].copy()
    # Garantiere mindestens 1 Pixel Breite je Zelle (auch bei sehr kleinen Testbildern)
    empty = ends <= starts
    if np.any(empty):
        starts = np.minimum(starts, img_dim - 1)
        ends = np.maximum(ends, starts + 1)
    return starts, ends


def _uniform_bounds(img_dim: int, n_cells: int = PERIPH_SIZE) -> tuple[np.ndarray, np.ndarray]:
    edges = np.clip(np.round(np.linspace(0.0, float(img_dim), n_cells + 1)).astype(np.int64), 0, img_dim)
    edges[0] = 0
    edges[-1] = img_dim
    starts = np.minimum(edges[:-1], img_dim - 1)
    ends = np.maximum(edges[1:], starts + 1)
    return starts, ends


def _get_grid_spec(h: int, w: int) -> _GridSpec:
    key = (int(h), int(w))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    fov_x0, fov_x1 = _warp_axis_bounds(w, CANONICAL_W, FOVEA_SIZE)
    fov_y0, fov_y1 = _warp_axis_bounds(h, CANONICAL_H, FOVEA_SIZE)
    fov_area = ((fov_y1 - fov_y0)[:, None] * (fov_x1 - fov_x0)[None, :])[..., None].astype(np.float64)

    per_x0, per_x1 = _uniform_bounds(w, PERIPH_SIZE)
    per_y0, per_y1 = _uniform_bounds(h, PERIPH_SIZE)
    per_area = ((per_y1 - per_y0)[:, None] * (per_x1 - per_x0)[None, :])[..., None].astype(np.float64)

    spec = _GridSpec(
        fov_x0=fov_x0,
        fov_x1=fov_x1,
        fov_y0=fov_y0,
        fov_y1=fov_y1,
        fov_area=fov_area,
        per_x0=per_x0,
        per_x1=per_x1,
        per_y0=per_y0,
        per_y1=per_y1,
        per_area=per_area,
    )
    _GRID_CACHE[key] = spec
    return spec


def _box_mean(sat: np.ndarray, x0: np.ndarray, x1: np.ndarray, y0: np.ndarray, y1: np.ndarray, area: np.ndarray) -> np.ndarray:
    tot = (
        sat[y1[:, None], x1[None, :]]
        - sat[y0[:, None], x1[None, :]]
        - sat[y1[:, None], x0[None, :]]
        + sat[y0[:, None], x0[None, :]]
    )
    mean = np.clip(np.rint(tot / area), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(mean.transpose(2, 0, 1))


def extract_retina_v1(rgb_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Berechnet `(fovea_rgb[3,48,48], periph_rgb[3,16,16])` aus einem RGB-Bild `(H, W, 3)`."""
    arr = np.asarray(rgb_frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < FOVEA_SIZE or w < FOVEA_SIZE:
        raise ValueError(f"Image too small ({h}x{w}); minimum size is {FOVEA_SIZE}x{FOVEA_SIZE}")

    spec = _get_grid_spec(h, w)
    sat = np.zeros((h + 1, w + 1, 3), dtype=np.int64)
    np.cumsum(arr, axis=0, dtype=np.int64, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, dtype=np.int64, out=sat[1:, 1:])

    fovea = _box_mean(sat, spec.fov_x0, spec.fov_x1, spec.fov_y0, spec.fov_y1, spec.fov_area)
    periph = _box_mean(sat, spec.per_x0, spec.per_x1, spec.per_y0, spec.per_y1, spec.per_area)
    return fovea, periph
