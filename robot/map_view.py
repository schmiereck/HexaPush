"""Passive 2D top-down visualization of the robot's internal metric map (GyroPose / PoseFilter + CommandStack).

Purely read-only rendering using Pillow + NumPy so it works in both ProveNet and NetResearch venvs (no cv2 required).
Used side-by-side in the live HUD (`robot/live_fsm.py`) and in the simulator GUI (`tools/sim_view.py`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot.language.world import world_from_e3a
from robot.target_memory import HFOV

TABLE_X = 0.75
TABLE_Y = 0.40
CAN_R = 0.033
GOAL_BOARD_HALF_Y = 0.105
GOAL_OVERLAP_HALF_Y = 0.140
HOLD_OFFSET_M = 0.135
AVOID_BODY_M = 0.25

CAN_LETTERS = ("R", "G", "B", "Y")
CAN_RGB_FRESH = (
    (225, 58, 52),   # red
    (46, 184, 78),   # green
    (48, 128, 235),  # blue
    (232, 196, 36),  # yellow
)
CAN_RGB_STALE = (
    (185, 118, 116),
    (118, 168, 130),
    (118, 146, 188),
    (188, 174, 112),
)


@dataclass
class MapSnapshot:
    """Read-only view of the robot's internal map for a single frame."""

    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cov_xy: np.ndarray | None = None
    pose_valid: bool = False
    cans_xy: np.ndarray = field(default_factory=lambda: np.full((4, 2), np.nan, dtype=float))
    can_known: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=bool))
    can_age: np.ndarray = field(default_factory=lambda: np.full(4, 10**6, dtype=int))
    head_pan_deg: float = 0.0
    target_can: int | None = None
    held_can: int | None = None
    target_xy: tuple[float, float] | None = None
    target_tol_m: float | None = None
    avoid_cans: tuple[int, ...] = ()
    order_action: str = ""
    order_label: str = ""
    phase_label: str = ""
    active_net: str = ""
    net_active: bool = False
    avoid_active: bool = False
    avoid_steps: int = 0
    no_progress: int = 0
    gt_pose: tuple[float, float, float] | None = None
    gt_cans_xy: np.ndarray | None = None
    extra_objects: tuple[tuple[float, float, float], ...] = ()      # x, y, radius (m) from the open map (robot/planner/open_map.py)


def snapshot_from_stack(
    stack: Any,
    head_pan_deg: float = 0.0,
    gt_pose: tuple[float, float, float] | None = None,
    gt_cans_xy: np.ndarray | None = None,
) -> MapSnapshot:
    """Extract a read-only MapSnapshot from CommandStack, PlannerStack, RLPushStack, or a bare PoseFilter."""
    if stack is None:
        return MapSnapshot(head_pan_deg=float(head_pan_deg), gt_pose=gt_pose, gt_cans_xy=gt_cans_xy)

    pf = getattr(stack, "pf", stack)
    pose_arr = np.asarray(getattr(pf, "pose", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
    pose = (float(pose_arr[0]), float(pose_arr[1]), float(pose_arr[2]))
    cov = getattr(pf, "cov", None)
    cov_xy = np.asarray(cov, dtype=float)[:2, :2].copy() if cov is not None else None
    pose_valid = bool(getattr(pf, "pose_valid", False))

    cans_xy = np.full((4, 2), np.nan, dtype=float)
    can_known = np.zeros(4, dtype=bool)
    can_age = np.asarray(getattr(pf, "can_age", np.full(4, 10**6)), dtype=int).reshape(4).copy()
    has_stack_held = hasattr(stack, "held")
    held_can: int | None = getattr(stack, "held", None) if has_stack_held else None
    if held_can is not None:
        held_can = int(held_can)

    # Prefer world_from_e3a() when an E3aState is available so the drawn map matches the robot's resolver exactly.
    now = getattr(stack, "_now", None)
    st = now[0] if (now is not None and len(now) >= 1) else None
    cs = now[1] if (now is not None and len(now) >= 2) else None
    if st is None and hasattr(stack, "state") and callable(stack.state):
        try:
            st = stack.state(float(head_pan_deg))
        except Exception:
            st = None
    if st is not None:
        active_tc = getattr(getattr(stack, "expert", None), "tc", None)
        ws = world_from_e3a(st, cs, None if active_tc is None else int(active_tc))
        pose_valid = ws.pose is not None
        if ws.pose is not None:
            pose = ws.pose
        for k, xy in ws.cans.items():
            cans_xy[k] = xy
            can_known[k] = True
        if not has_stack_held and ws.carried is not None:
            held_can = int(ws.carried)
        can_age = np.asarray(st.can_age_steps, dtype=int).reshape(4).copy()
        head_pan_deg = float(ws.head_pan_deg)
    elif hasattr(pf, "cans_world"):
        cans_xy = np.asarray(pf.cans_world(), dtype=float).reshape(4, 2).copy()
        can_known = np.asarray(pf.cans_known(), dtype=bool).reshape(4).copy() if hasattr(pf, "cans_known") else np.isfinite(cans_xy).all(1)

    target_can: int | None = None
    target_xy: tuple[float, float] | None = None
    target_tol_m: float | None = None
    avoid_cans: tuple[int, ...] = ()
    order_action = ""
    order_label = ""
    phase_label = ""
    active_net = ""
    net_active = False
    avoid_active = False
    avoid_steps = 0
    no_progress = int(getattr(stack, "no_progress_steps", 0))

    has_order_attr = hasattr(stack, "order")
    order = getattr(stack, "order", None)
    if not has_order_attr:
        expert = getattr(stack, "expert", None)
        if expert is not None and hasattr(expert, "tc"):
            tc_val = getattr(expert, "tc", None)
            if tc_val is not None and 0 <= int(tc_val) < 4:
                target_can = int(tc_val)

    last = getattr(stack, "last", None)
    if last is not None and len(last) >= 1 and last[0] is not None:
        phase_label = str(getattr(last[0], "phase_tag", "") or "")

    if order is not None:
        order_action = str(getattr(order, "action", "") or "")
        if getattr(order, "can", None) is not None:
            target_can = int(order.can)
        avoid_cans = tuple(int(k) for k in (getattr(order, "avoid", ()) or ()) if 0 <= int(k) < 4)
        order_label = order_action
        if target_can is not None and order_action in ("GRAB", "TRANSPORT"):
            order_label = f"{order_action} {CAN_LETTERS[target_can]}"
        if avoid_cans:
            order_label += " !" + "".join(CAN_LETTERS[k] for k in avoid_cans)
        txy = getattr(order, "target_xy", None)
        if txy is not None:
            target_xy = (float(txy[0]), float(txy[1]))
            # If CommandStack has dynamic target resolution (anchored to moved cans), prefer it without mutating state.
            if now is not None and hasattr(stack, "_target_now"):
                try:
                    t_now = stack._target_now(now[0])
                    if t_now is not None and np.isfinite(t_now).all():
                        target_xy = (float(t_now[0]), float(t_now[1]))
                except Exception:
                    pass
        tol = getattr(order, "tol_m", None)
        if tol is not None and math.isfinite(float(tol)) and float(tol) > 0:
            target_tol_m = float(tol)

    # Check active controller: only report a push net when CommandStack._last_net is True (otherwise "Skript").
    rl = getattr(stack, "rl", None)
    net = getattr(rl, "net", None) if rl is not None else getattr(stack, "net", None)
    if net is not None:
        avoid_steps = int(getattr(net, "avoid_steps", 0)) if hasattr(net, "avoid_steps") else 0
        if hasattr(stack, "_last_net") and not bool(getattr(stack, "_last_net", False)):
            active_net = "Skript"
            net_active = False
            avoid_active = False
        elif hasattr(net, "avoid_steps") and hasattr(net, "_last"):
            net_active = True
            avoid_active = bool(getattr(net, "_last", False))
            active_net = "t2_r2 (AVOID)" if avoid_active else "ppo_e6_s0"
        else:
            net_active = True
            active_net = type(net).__name__

    return MapSnapshot(
        pose=pose,
        cov_xy=cov_xy,
        pose_valid=pose_valid,
        cans_xy=cans_xy,
        can_known=can_known,
        can_age=can_age,
        head_pan_deg=float(head_pan_deg),
        target_can=target_can,
        held_can=held_can,
        target_xy=target_xy,
        target_tol_m=target_tol_m,
        avoid_cans=avoid_cans,
        order_action=order_action,
        order_label=order_label,
        phase_label=phase_label,
        active_net=active_net,
        net_active=net_active,
        avoid_active=avoid_active,
        avoid_steps=avoid_steps,
        no_progress=no_progress,
        gt_pose=gt_pose,
        gt_cans_xy=None if gt_cans_xy is None else np.asarray(gt_cans_xy, dtype=float).reshape(4, 2).copy(),
    )


_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def _load_font(size: int) -> ImageFont.ImageFont:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(name, size)
            _FONT_CACHE[size] = font
            return font
        except OSError:
            continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _dashed_line(draw: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float], fill, width: int = 1, dash: float = 6.0, gap: float = 4.0) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    s = 0.0
    while s < dist:
        e = min(dist, s + dash)
        draw.line((p0[0] + ux * s, p0[1] + uy * s, p0[0] + ux * e, p0[1] + uy * e), fill=fill, width=width)
        s += dash + gap


def _ellipse_points(cx: float, cy: float, cov_xy: np.ndarray, n_sigma: float, to_px, n_pts: int = 36) -> list[tuple[float, float]] | None:
    if cov_xy is None or not np.isfinite(cov_xy).all():
        return None
    sym = 0.5 * (cov_xy + cov_xy.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, 1e-9)
    radii = n_sigma * np.sqrt(vals)
    # Cap huge unanchored covariance visually so it stays inside the viewport cleanly.
    radii = np.minimum(radii, 0.45)
    angles = np.linspace(0.0, math.tau, n_pts, endpoint=False)
    pts = []
    for a in angles:
        v = vecs @ np.array([radii[0] * math.cos(a), radii[1] * math.sin(a)])
        pts.append(to_px(cx + float(v[0]), cy + float(v[1])))
    return pts


def render_map(
    snap: MapSnapshot,
    width: int = 520,
    height: int = 480,
    flip_180: bool = False,
) -> np.ndarray:
    """Render a MapSnapshot into an RGB uint8 numpy array of shape (height, width, 3)."""
    img = Image.new("RGB", (width, height), (24, 28, 34))
    draw = ImageDraw.Draw(img, "RGBA")

    f_title = _load_font(14)
    f_med = _load_font(12)
    f_small = _load_font(11)

    compact = height < 420
    header_h = 44 if compact else 54
    footer_h = 52 if compact else 66
    pad_x = 22 if compact else 26
    pad_y = 10 if compact else 18

    avail_w = max(80, width - 2 * pad_x)
    avail_h = max(80, height - header_h - footer_h - 2 * pad_y)
    scale = min(avail_w / (2.0 * TABLE_X), avail_h / (2.0 * TABLE_Y))
    ox = width * 0.5
    oy = header_h + pad_y + avail_h * 0.5
    sign = -1.0 if flip_180 else 1.0

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        return (ox + sign * wx * scale, oy - sign * wy * scale)

    # -- Header bar ---------------------------------------------------------------------------------------------------
    draw.rectangle((0, 0, width, header_h), fill=(18, 21, 27))
    draw.line((0, header_h, width, header_h), fill=(52, 60, 74), width=1)
    title = "Roboter-Karte (intern)"
    if snap.order_label:
        title += f"  |  {snap.order_label}"
    elif snap.phase_label:
        title += f"  |  {snap.phase_label}"
    draw.text((10, 7), title, fill=(235, 240, 248), font=f_title)

    # Status pills on second header line
    py_pill = 22 if compact else 28
    px_cursor = 10
    if not snap.pose_valid:
        pill = "POSE UNBEKANNT"
        pw = max(108, len(pill) * 7 + 12)
        draw.rounded_rectangle((px_cursor, py_pill, px_cursor + pw, py_pill + 18), radius=4, fill=(180, 90, 24))
        draw.text((px_cursor + 6, py_pill + 3), pill, fill=(255, 255, 255), font=f_small)
        px_cursor += pw + 8
    if snap.active_net:
        pill_bg = (212, 114, 24) if snap.avoid_active else ((44, 96, 152) if snap.net_active else (74, 82, 96))
        pill = snap.active_net
        if snap.net_active and snap.avoid_steps > 0:
            pill += f" [{snap.avoid_steps}]"
        pw = max(72, len(pill) * 7 + 12)
        draw.rounded_rectangle((px_cursor, py_pill, px_cursor + pw, py_pill + 18), radius=4, fill=pill_bg)
        draw.text((px_cursor + 6, py_pill + 3), pill, fill=(255, 255, 255), font=f_small)
        px_cursor += pw + 8
    if snap.phase_label and snap.order_label:
        draw.text((px_cursor, py_pill + 3), f"phase={snap.phase_label}", fill=(170, 182, 200), font=f_small)
        px_cursor += len(snap.phase_label) * 7 + 52
    if snap.no_progress > 0:
        np_col = (240, 175, 70) if snap.no_progress >= 10 else (150, 162, 180)
        draw.text((px_cursor, py_pill + 3), f"still={snap.no_progress}", fill=np_col, font=f_small)

    # -- Arena table & grid -------------------------------------------------------------------------------------------
    x0, y0 = to_px(-TABLE_X * sign, TABLE_Y * sign)
    x1, y1 = to_px(TABLE_X * sign, -TABLE_Y * sign)
    tx0, tx1 = min(x0, x1), max(x0, x1)
    ty0, ty1 = min(y0, y1), max(y0, y1)

    draw.rectangle((tx0 - 6, ty0 - 6, tx1 + 6, ty1 + 6), fill=(62, 68, 78))
    draw.rectangle((tx0, ty0, tx1, ty1), fill=(228, 224, 212), outline=(92, 98, 108), width=2)

    # 25 cm grid
    for gx in (-0.50, -0.25, 0.0, 0.25, 0.50):
        a, b = to_px(gx, -TABLE_Y), to_px(gx, TABLE_Y)
        draw.line((*a, *b), fill=(208, 204, 192), width=1)
    for gy in (-0.25, 0.0, 0.25):
        a, b = to_px(-TABLE_X, gy), to_px(TABLE_X, gy)
        draw.line((*a, *b), fill=(208, 204, 192), width=1)
    # Center mark
    cx0, cy0 = to_px(0.0, 0.0)
    draw.line((cx0 - 6, cy0, cx0 + 6, cy0), fill=(155, 150, 140), width=1)
    draw.line((cx0, cy0 - 6, cx0, cy0 + 6), fill=(155, 150, 140), width=1)

    # Axis labels (placed inside the table corners so they never clip in compact heights)
    draw.text((tx0 + 6, ty0 + 3), "+y" if not flip_180 else "-y", fill=(135, 130, 120), font=f_small)
    draw.text((tx0 + 6, ty1 - 15), "-y" if not flip_180 else "+y", fill=(135, 130, 120), font=f_small)

    # -- Things of the open map, faint and under everything the robot works with ------------------------------------------
    for ex, ey, er in snap.extra_objects:
        if not (math.isfinite(ex) and math.isfinite(ey) and math.isfinite(er)):
            continue
        ep, r_px = to_px(ex, ey), max(5.0, er * scale)
        draw.ellipse((ep[0] - r_px, ep[1] - r_px, ep[0] + r_px, ep[1] + r_px), fill=(128, 90, 170, 50), outline=(128, 90, 170, 130), width=1)

    # -- Goals A (-0.75) and B (+0.75) --------------------------------------------------------------------------------
    for gx, label, col in ((-TABLE_X, "A", (42, 148, 175)), (TABLE_X, "B", (46, 158, 118))):
        # 14 cm overlap band (subtle)
        p_o0, p_o1 = to_px(gx, -GOAL_OVERLAP_HALF_Y), to_px(gx, GOAL_OVERLAP_HALF_Y)
        draw.line((*p_o0, *p_o1), fill=(*col, 110), width=8)
        # 10.5 cm goal board (bold)
        p_g0, p_g1 = to_px(gx, -GOAL_BOARD_HALF_Y), to_px(gx, GOAL_BOARD_HALF_Y)
        draw.line((*p_g0, *p_g1), fill=col, width=5)
        lx, ly = to_px(gx, 0.0)
        off = -18 if (gx * sign < 0) else 8
        draw.text((lx + off, ly - 7), label, fill=(225, 235, 245), font=f_title)

    # -- Avoid zone & target overlays ---------------------------------------------------------------------------------
    rx, ry, ryaw = snap.pose
    rp = to_px(rx, ry)

    # Target point + dashed trajectory line
    if snap.target_xy is not None:
        tp = to_px(*snap.target_xy)
        if snap.target_tol_m is not None:
            tr = max(4.0, snap.target_tol_m * scale)
            draw.ellipse((tp[0] - tr, tp[1] - tr, tp[0] + tr, tp[1] + tr), fill=(52, 152, 219, 32), outline=(42, 118, 184, 190), width=1)
        start_pt = rp
        if (
            snap.order_action == "TRANSPORT"
            and snap.target_can is not None
            and snap.can_known[snap.target_can]
            and np.isfinite(snap.cans_xy[snap.target_can]).all()
        ):
            start_pt = to_px(*snap.cans_xy[snap.target_can])
        _dashed_line(draw, start_pt, tp, fill=(46, 112, 178, 180), width=2)
        draw.line((tp[0] - 6, tp[1], tp[0] + 6, tp[1]), fill=(28, 92, 165), width=2)
        draw.line((tp[0], tp[1] - 6, tp[0], tp[1] + 6), fill=(28, 92, 165), width=2)

    # Marked avoid cans: 25 cm robot clearance zone
    for k in snap.avoid_cans:
        if snap.can_known[k] and np.isfinite(snap.cans_xy[k]).all():
            ap = to_px(*snap.cans_xy[k])
            ar = AVOID_BODY_M * scale
            draw.ellipse((ap[0] - ar, ap[1] - ar, ap[0] + ar, ap[1] + ar), fill=(230, 126, 34, 24), outline=(211, 84, 0, 145), width=1)

    # -- Optional Ground-Truth ghost overlay (Sim GUI only) -----------------------------------------------------------
    if snap.gt_pose is not None:
        gx, gy, gyaw = snap.gt_pose
        gp = to_px(gx, gy)
        gr = 0.095 * scale
        draw.ellipse((gp[0] - gr, gp[1] - gr, gp[0] + gr, gp[1] + gr), outline=(30, 140, 160, 170), width=2)
        gh = to_px(gx + 0.14 * math.cos(gyaw), gy + 0.14 * math.sin(gyaw))
        draw.line((*gp, *gh), fill=(30, 140, 160, 190), width=2)
        if snap.pose_valid:
            _dashed_line(draw, rp, gp, fill=(30, 140, 160, 120), width=1, dash=3.0, gap=3.0)
    if snap.gt_cans_xy is not None:
        cr_gt = max(6.0, CAN_R * scale)
        for k in range(4):
            if np.isfinite(snap.gt_cans_xy[k]).all():
                gp = to_px(float(snap.gt_cans_xy[k, 0]), float(snap.gt_cans_xy[k, 1]))
                draw.ellipse((gp[0] - cr_gt, gp[1] - cr_gt, gp[0] + cr_gt, gp[1] + cr_gt), outline=(*CAN_RGB_FRESH[k], 170), width=2)
                if snap.can_known[k] and np.isfinite(snap.cans_xy[k]).all():
                    ep = to_px(float(snap.cans_xy[k, 0]), float(snap.cans_xy[k, 1]))
                    _dashed_line(draw, ep, gp, fill=(*CAN_RGB_FRESH[k], 130), width=1, dash=3.0, gap=3.0)

    # -- Robot uncertainty ellipse, FOV cone & body -------------------------------------------------------------------
    if snap.cov_xy is not None:
        pts2 = _ellipse_points(rx, ry, snap.cov_xy, 2.0, to_px)
        pts1 = _ellipse_points(rx, ry, snap.cov_xy, 1.0, to_px)
        if pts2:
            draw.polygon(pts2, fill=(52, 152, 219, 26), outline=(52, 152, 219, 100))
        if pts1:
            draw.polygon(pts1, fill=(52, 152, 219, 44), outline=(36, 118, 184, 175))

    # Camera FOV cone (+-HFOV/2 = +-26.5 deg around yaw + head_pan)
    fov_len = 0.42
    cam_yaw = ryaw + math.radians(snap.head_pan_deg)
    fov_half = math.radians(0.5 * HFOV)
    fov_poly = [rp]
    for frac in np.linspace(-1.0, 1.0, 9):
        ang = cam_yaw + frac * fov_half
        fov_poly.append(to_px(rx + fov_len * math.cos(ang), ry + fov_len * math.sin(ang)))
    draw.polygon(fov_poly, fill=(56, 132, 214, 34), outline=(56, 132, 214, 90))

    # Robot body + pusher fork + heading arrow
    body_r = max(10.0, 0.095 * scale)
    body_fill = (54, 68, 86, 225) if snap.pose_valid else (175, 100, 38, 170)
    body_out = (24, 34, 48, 255) if snap.pose_valid else (225, 125, 32, 255)
    draw.ellipse((rp[0] - body_r, rp[1] - body_r, rp[0] + body_r, rp[1] + body_r), fill=body_fill, outline=body_out, width=2)

    # Pusher U-fork ahead of robot
    c_r, s_r = math.cos(ryaw), math.sin(ryaw)
    for side in (-1.0, 1.0):
        p_base = to_px(rx + 0.08 * c_r - side * 0.055 * s_r, ry + 0.08 * s_r + side * 0.055 * c_r)
        p_tip = to_px(rx + 0.175 * c_r - side * 0.055 * s_r, ry + 0.175 * s_r + side * 0.055 * c_r)
        draw.line((*p_base, *p_tip), fill=(40, 48, 58), width=2)

    # Heading arrow
    p_hd = to_px(rx + 0.145 * c_r, ry + 0.145 * s_r)
    draw.line((*rp, *p_hd), fill=(245, 248, 252), width=3)

    # -- 4 Cans on the robot's map ------------------------------------------------------------------------------------
    can_r_px = max(8.0, CAN_R * scale * 1.15)
    for k in range(4):
        if not snap.can_known[k] or not np.isfinite(snap.cans_xy[k]).all():
            continue
        cx, cy = float(snap.cans_xy[k, 0]), float(snap.cans_xy[k, 1])
        cp = to_px(cx, cy)
        age = int(snap.can_age[k])
        is_fresh = age <= 0
        is_stale = age > 15
        fill_rgb = CAN_RGB_STALE[k] if is_stale else CAN_RGB_FRESH[k]
        alpha = 155 if is_stale else (255 if is_fresh else 220)

        # Avoid halo
        if k in snap.avoid_cans:
            hr = can_r_px + 6
            draw.ellipse((cp[0] - hr, cp[1] - hr, cp[0] + hr, cp[1] + hr), outline=(220, 72, 24, 240), width=3)
        # Target can halo
        if snap.target_can == k:
            hr = can_r_px + 4
            draw.ellipse((cp[0] - hr, cp[1] - hr, cp[0] + hr, cp[1] + hr), outline=(25, 118, 210, 240), width=2)
        # Held can gold ring
        if snap.held_can == k:
            hr = can_r_px + 7
            draw.ellipse((cp[0] - hr, cp[1] - hr, cp[0] + hr, cp[1] + hr), outline=(245, 198, 20, 255), width=2)

        outline = (22, 26, 32, 255) if not is_stale else (90, 96, 108, 220)
        draw.ellipse((cp[0] - can_r_px, cp[1] - can_r_px, cp[0] + can_r_px, cp[1] + can_r_px), fill=(*fill_rgb, alpha), outline=outline, width=2)
        txt_col = (18, 20, 24) if k == 3 else (255, 255, 255)
        draw.text((cp[0] - 4, cp[1] - 6), CAN_LETTERS[k], fill=txt_col, font=f_small)
        if age > 0 and age < 10**5:
            draw.text((cp[0] + can_r_px + 2, cp[1] - 6), f"t-{age}", fill=(58, 64, 74), font=f_small)

    # -- Footer bar: pose telemetry + 4 can chips ---------------------------------------------------------------------
    fy = height - footer_h
    draw.rectangle((0, fy, width, height), fill=(18, 21, 27))
    draw.line((0, fy, width, fy), fill=(52, 60, 74), width=1)

    sig_txt = ""
    if snap.cov_xy is not None and np.isfinite(snap.cov_xy).all():
        sig_cm = 100.0 * math.sqrt(max(0.0, 0.5 * float(snap.cov_xy[0, 0] + snap.cov_xy[1, 1])))
        sig_txt = f"  sigma={sig_cm:.1f}cm"
    pose_line = f"Pose: x={rx:+.2f}m  y={ry:+.2f}m  yaw={math.degrees(ryaw):+.0f}deg  pan={snap.head_pan_deg:+.0f}deg{sig_txt}"
    draw.text((10, fy + (5 if compact else 8)), pose_line, fill=(215, 224, 238), font=f_med)

    chip_x = 10
    chip_y = fy + (25 if compact else 33)
    for k in range(4):
        known = bool(snap.can_known[k] and np.isfinite(snap.cans_xy[k]).all())
        age = int(snap.can_age[k])
        if snap.held_can == k:
            state = "Griff"
        elif not known:
            state = "?"
        elif age <= 0:
            state = "neu"
        else:
            state = f"t-{age}"
        tag = f"{CAN_LETTERS[k]}:{state}"
        if k == snap.target_can:
            tag = "*" + tag
        if k in snap.avoid_cans:
            tag += "!"
        cw = max(72, len(tag) * 7 + 22)
        bg = (36, 42, 52) if known else (26, 30, 38)
        draw.rounded_rectangle((chip_x, chip_y, chip_x + cw, chip_y + 22), radius=4, fill=bg, outline=(58, 66, 80), width=1)
        dot_col = CAN_RGB_FRESH[k] if known else (90, 96, 108)
        draw.ellipse((chip_x + 6, chip_y + 6, chip_x + 16, chip_y + 16), fill=dot_col)
        draw.text((chip_x + 21, chip_y + 4), tag, fill=(225, 232, 242) if known else (130, 138, 152), font=f_small)
        chip_x += cw + 8

    return np.asarray(img, dtype=np.uint8)


def render_map_bgr(
    snap: MapSnapshot,
    width: int = 520,
    height: int = 480,
    flip_180: bool = False,
) -> np.ndarray:
    """Same as render_map(), returned in OpenCV BGR uint8 order."""
    return render_map(snap, width=width, height=height, flip_180=flip_180)[:, :, ::-1].copy()


__all__ = ["MapSnapshot", "snapshot_from_stack", "render_map", "render_map_bgr"]
