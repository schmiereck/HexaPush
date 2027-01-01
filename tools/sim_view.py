"""Interactive HexaPush simulator viewer for `sim_s1_v7` (and `v5`/`v6` comparison).

Designed to compare both external robot motion (1-second animated tripod gait wobble, asymmetric turns/arcs)
and the onboard camera view (640x480 + retina 16x16/48x48, real ~0.64x head pan, camera settle wobble)
directly against the real RaspClaws robot.

Usage (from HexaPush or anywhere, using ProveNet or NetResearch venv):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe C:\\Users\\thomas\\Projekte\\HexaPush\\tools\\sim_view.py
    C:\\Users\\thomas\\Projekte\\NetResearch\\.venv\\Scripts\\python.exe C:\\Users\\thomas\\Projekte\\HexaPush\\tools\\sim_view.py --spec sim_s1_v7 --can-look --scene-look
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from sim.hexapush_sim import (  # noqa: E402
    GOALS_XY,
    MOTION,
    MOTION_V5,
    MOTION_V7,
    SIM_SPECS,
    HexaPushSim,
    Randomization,
    SimConfig,
)
from sim.safety_detector import (  # noqa: E402
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_NAMES,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    apply_safety_shield_v1,
)

OV_W, OV_H = 640, 480


def make_sim(
    seed: int,
    task: int,
    spec: str = "sim_s1_v7",
    can_look: bool = True,
    scene_look: bool = True,
    real_look: bool = False,
    env_preset: str = "random",
    foreign: int = 0,
) -> tuple[HexaPushSim, dict]:
    """Create a HexaPushSim instance with realistic defaults (opt-in `sim_s1_v7`)."""
    R = Randomization(
        can_bands_p=0.0,
        can_rubber_p=1.0 if can_look else 0.0,
        can_real_rgb_p=1.0 if (can_look and env_preset == "real_lab") else (0.7 if can_look else 0.0),
        can_light_lid_p=0.0,
        can_rim_p=0.9 if can_look else 0.0,
        clutter_p=0.8 if (scene_look or real_look) else 0.0,
        goal_look_p=0.8 if (scene_look or real_look) else 0.0,
        real_look_p=0.9 if real_look else 0.0,
        yellow_corner_p=0.8 if (scene_look or real_look) else 0.0,
        env_preset=env_preset,
        camera_look=real_look,
        foreign=(foreign, foreign),
    )
    sim = HexaPushSim(SimConfig(rand=R, max_steps=10_000, spec=spec), seed=seed)
    obs = sim.reset(task)
    return sim, obs


def make_planner_stack(sim: HexaPushSim, expert_kind: str = "goal"):
    """Build a standalone E3a->E3b->E2->E1 PlannerStack using the sim's motion model."""
    from robot.planner.e2_compass import Compass, CompassParams
    from robot.planner.e3b_experts import CollectAllToCenter, PushAllToCorners, PushToPoint, SingleCanToGoal
    from robot.planner.stack import PlannerStack
    from robot.target_memory import PoseFilter, PoseParams

    motion = MOTION_V7 if sim.cfg.spec == "sim_s1_v7" else MOTION_V5 if sim.cfg.spec in ("sim_s1_v5", "sim_s1_v6") else MOTION
    pf = PoseFilter(PoseParams(motion=motion), init=sim.robot_pose().tolist(), init_sd=(0.04, 5.0))
    pf.anchored = True
    if expert_kind == "center":
        expert = PushToPoint(sim.task_id, point=(0.0, 0.0))
    elif expert_kind == "collect":
        expert = CollectAllToCenter()
    elif expert_kind == "corners":
        expert = PushAllToCorners()
    else:
        expert = SingleCanToGoal(sim.task_id, push_to_goal=True)
    return PlannerStack(expert, pf, compass=Compass(CompassParams(look_head=False)), fix_pan_max_deg=7.5)


def gt_percept_for_sim(sim: HexaPushSim) -> tuple[np.ndarray, np.ndarray]:
    """Compute geometric body-frame positions [6,2] and visibility [6] directly from MuJoCo state."""
    from robot.target_memory import OBJ_Z, in_view

    cans_rel = sim.to_robot(sim.cans_xyz()[:, :2])
    goals_rel = sim.to_robot(GOALS_XY)
    pos = np.vstack([cans_rel, goals_rel]).astype(np.float32)
    pan_eff = float(sim.gt()["gt_head_pan_tilt_deg"][0])
    tilt = float(sim.tilt)
    vis = np.array(
        [1.0 if in_view(pos[k], pan_eff, tilt, *OBJ_Z[k], margin_deg=0.0) else 0.0 for k in range(6)],
        dtype=np.float32,
    )
    return pos, vis


def step_delta_body(p0: np.ndarray, p1: np.ndarray) -> tuple[float, float, float]:
    """Compute (fwd_cm, left_cm, yaw_deg) of a single step in the body frame at p0."""
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    c, s = math.cos(float(p0[2])), math.sin(float(p0[2]))
    fwd_cm = 100.0 * (c * dx + s * dy)
    left_cm = 100.0 * (-s * dx + c * dy)
    dyaw = math.degrees((float(p1[2] - p0[2]) + math.pi) % (2.0 * math.pi) - math.pi)
    return fwd_cm, left_cm, dyaw


def native(a: argparse.Namespace) -> None:
    """Open MuJoCo's native 3D viewer on the exact same scene/spec."""
    import mujoco.viewer

    sim, _ = make_sim(a.seed, a.task, a.spec, a.can_look, a.scene_look, a.real_look, a.env_preset, a.foreign)
    mujoco.viewer.launch(sim.model, sim.data)


class SimViewApp:
    def __init__(self, a: argparse.Namespace):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.a = a
        self.root = tk.Tk()
        self.root.title("HexaPush Sim Viewer — Außenansicht & Bordkamera")

        self.seed = tk.IntVar(value=a.seed)
        self.task = tk.IntVar(value=a.task)
        self.spec = tk.StringVar(value=a.spec)
        self.can_look = tk.BooleanVar(value=a.can_look)
        self.scene_look = tk.BooleanVar(value=a.scene_look)
        self.real_look = tk.BooleanVar(value=a.real_look)
        self.env_preset = tk.StringVar(value=a.env_preset)
        self.animate = tk.BooleanVar(value=not a.no_animate)
        self.follow_robot = tk.BooleanVar(value=False)
        self.show_gt_map = tk.BooleanVar(value=True)
        self.expert_kind = tk.StringVar(value="goal")

        bar = tk.Frame(self.root)
        bar.pack(fill="x", padx=4, pady=2)
        tk.Label(bar, text="Spec").pack(side="left")
        tk.OptionMenu(bar, self.spec, *SIM_SPECS, command=lambda _v: self.new_scene()).pack(side="left")
        tk.Label(bar, text=" Raum").pack(side="left")
        tk.OptionMenu(bar, self.env_preset, "random", "real_lab", command=lambda _v: self.new_scene()).pack(side="left")
        tk.Label(bar, text=" Seed").pack(side="left")
        tk.Spinbox(bar, from_=0, to=10**6, width=6, textvariable=self.seed, command=self.new_scene).pack(side="left")
        tk.Label(bar, text=" Task").pack(side="left")
        tk.Spinbox(bar, from_=0, to=7, width=2, textvariable=self.task, command=self.new_scene).pack(side="left")
        tk.Checkbutton(bar, text="Dosen-Look", variable=self.can_look, command=self.new_scene).pack(side="left")
        tk.Checkbutton(bar, text="Szenen-Look", variable=self.scene_look, command=self.new_scene).pack(side="left")
        tk.Checkbutton(bar, text="Echt-Look", variable=self.real_look, command=self.new_scene).pack(side="left")
        tk.Checkbutton(bar, text="1s-Animation", variable=self.animate).pack(side="left")
        tk.Button(bar, text="Neue Szene (n)", command=self.next_scene).pack(side="left", padx=2)
        tk.Button(bar, text="PNG (p)", command=self.save).pack(side="left", padx=2)
        tk.Button(bar, text="3D-Viewer", command=self.open_native).pack(side="left", padx=2)

        bar2 = tk.Frame(self.root)
        bar2.pack(fill="x", padx=4, pady=2)
        tk.Label(bar2, text="Außen-Kamera:").pack(side="left")
        tk.Button(bar2, text="Tisch schräg", command=lambda: self.set_cam_preset("observer")).pack(side="left", padx=2)
        tk.Button(bar2, text="Oben (Decke)", command=lambda: self.set_cam_preset("top")).pack(side="left", padx=2)
        tk.Button(bar2, text="Nah am Roboter", command=lambda: self.set_cam_preset("close")).pack(side="left", padx=2)
        tk.Checkbutton(bar2, text="Roboter folgen", variable=self.follow_robot, command=self.draw_overview).pack(
            side="left", padx=4
        )
        tk.Checkbutton(bar2, text="Wahrheit auf Karte", variable=self.show_gt_map, command=self.draw_map).pack(
            side="left", padx=4
        )
        tk.Label(bar2, text="  |  Planer (Leertaste):").pack(side="left")
        tk.OptionMenu(
            bar2, self.expert_kind, "goal", "center", "collect", "corners", command=lambda _v: self.reset_planner()
        ).pack(side="left")
        tk.Button(bar2, text="1 Schritt", command=self.planner_step).pack(side="left", padx=2)
        self.auto_btn = tk.Button(bar2, text="Auto-Play", command=self.toggle_auto)
        self.auto_btn.pack(side="left", padx=2)

        body = tk.Frame(self.root)
        body.pack()
        left = tk.Frame(body)
        left.grid(row=0, column=0, sticky="n")
        tk.Label(left, text="Bordkamera (640x480) + Retina (16x16 / 48x48)", font=("Segoe UI", 9, "bold")).pack()
        self.eye_lbl = tk.Label(left)
        self.eye_lbl.pack()
        self.ret_lbl = tk.Label(left)
        self.ret_lbl.pack(pady=(4, 0))

        right = tk.Frame(body)
        right.grid(row=0, column=1, sticky="n", padx=(6, 0))
        tk.Label(right, text="Außenansicht (Maus links: drehen | rechts: schieben | Rad: Zoom)", font=("Segoe UI", 9, "bold")).pack()
        self.ov_lbl = tk.Label(right)
        self.ov_lbl.pack()
        tk.Label(right, text="Roboter-Karte (intern — gestrichelt: Wahrheit)", font=("Segoe UI", 9, "bold")).pack(pady=(4, 0))
        self.map_lbl = tk.Label(right)
        self.map_lbl.pack()

        self.status = tk.Label(self.root, anchor="w", justify="left", font=("Consolas", 10))
        self.status.pack(fill="x", padx=6, pady=(4, 0))
        tk.Label(
            self.root,
            anchor="w",
            justify="left",
            fg="#555",
            text="Pfeile: Vor/Zurück/Drehen  |  a/s: Bogen links/rechts (ARC)  |  q/e/d/h: Kopf links/rechts/runter/home  |  "
                 "Shift+Pfeile: frei setzen  |  Leertaste: Planer-Schritt  |  n/r/p: neu/reset/PNG",
        ).pack(fill="x", padx=6, pady=(0, 4))

        bindings = {
            "<Up>": lambda _e: self.act(ACTION_FORWARD),
            "<Down>": lambda _e: self.act(ACTION_BACKWARD),
            "<Left>": lambda _e: self.act(ACTION_TURN_LEFT),
            "<Right>": lambda _e: self.act(ACTION_TURN_RIGHT),
            "a": lambda _e: self.act(ACTION_ARC_LEFT),
            "s": lambda _e: self.act(ACTION_ARC_RIGHT),
            "<Shift-Up>": lambda _e: self.nudge(0.02, 0.0),
            "<Shift-Down>": lambda _e: self.nudge(-0.02, 0.0),
            "<Shift-Left>": lambda _e: self.nudge(0.0, 5.0),
            "<Shift-Right>": lambda _e: self.nudge(0.0, -5.0),
            "q": lambda _e: self.act(ACTION_LOOK_LEFT),
            "e": lambda _e: self.act(ACTION_LOOK_RIGHT),
            "d": lambda _e: self.act(ACTION_LOOK_DOWN),
            "h": lambda _e: self.act(ACTION_LOOK_HOME),
            "<space>": lambda _e: self.planner_step(),
            "n": lambda _e: self.next_scene(),
            "r": lambda _e: self.new_scene(),
            "p": lambda _e: self.save(),
        }
        for key, fn in bindings.items():
            self.root.bind(key, fn)

        self.ov_lbl.bind("<ButtonPress-1>", self.press)
        self.ov_lbl.bind("<ButtonPress-3>", self.press)
        self.ov_lbl.bind("<B1-Motion>", lambda e: self.drag(e, "orbit"))
        self.ov_lbl.bind("<B3-Motion>", lambda e: self.drag(e, "pan"))
        self.ov_lbl.bind("<MouseWheel>", self.wheel)

        self.sim: HexaPushSim | None = None
        self.ov_r = None
        self.planner = None
        self.busy = False
        self.auto_running = False
        self.last_delta = (0.0, 0.0, 0.0)
        self.last_planner_info = "-"
        self.ov_cam = mujoco.MjvCamera()
        self.set_cam_preset("observer", redraw=False)
        self.last = "-"
        self.new_scene()

    # ------------------------------------------------------------ camera presets
    def set_cam_preset(self, preset: str, redraw: bool = True) -> None:
        c = self.ov_cam
        if preset == "top":
            self.follow_robot.set(False)
            c.lookat[:] = (0.0, 0.0, 0.0)
            c.distance, c.azimuth, c.elevation = 2.05, 90.0, -88.0
        elif preset == "close":
            self.follow_robot.set(True)
            if self.sim is not None:
                rx, ry, _ = self.sim.robot_pose()
                c.lookat[:] = (rx, ry, 0.06)
            else:
                c.lookat[:] = (0.0, 0.0, 0.06)
            c.distance, c.azimuth, c.elevation = 0.65, 90.0, -32.0
        else:  # observer: human standing beside the table
            self.follow_robot.set(False)
            c.lookat[:] = (0.0, 0.0, 0.04)
            c.distance, c.azimuth, c.elevation = 1.65, 90.0, -35.0
        if redraw and self.sim is not None:
            self.draw_overview()

    # ------------------------------------------------------------ scene
    def next_scene(self) -> None:
        self.stop_auto()
        self.seed.set(self.seed.get() + 1)
        self.new_scene()

    def reset_planner(self) -> None:
        if self.sim is not None:
            self.planner = make_planner_stack(self.sim, self.expert_kind.get())
            self.last_planner_info = f"Experte={self.expert_kind.get()} bereit"
            self.draw()

    def new_scene(self) -> None:
        self.stop_auto()
        if self.sim is not None:
            self.ov_r.close()
            self.sim.close()
        self.sim, self.obs = make_sim(
            self.seed.get(),
            self.task.get(),
            self.spec.get(),
            self.can_look.get(),
            self.scene_look.get(),
            self.real_look.get(),
            self.env_preset.get(),
            self.a.foreign,
        )
        self.ov_r = mujoco.Renderer(self.sim.model, OV_H, OV_W)
        self.planner = make_planner_stack(self.sim, self.expert_kind.get())
        self.oracle = self.open_map = None
        if self.a.foreign:                               # the second map, drawn faintly; the planner does not read it
            from robot.planner.open_map import OpenMap
            from sim.frame_oracle import OracleError, SimOracle

            self.oracle, self.open_map = SimOracle(self.sim, self.seed.get(), OracleError.some()), OpenMap()
        self.last = "reset"
        self.last_delta = (0.0, 0.0, 0.0)
        self.last_planner_info = f"Experte={self.expert_kind.get()} bereit"
        self.draw()

    def open_native(self) -> None:
        args = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--native",
            "--spec",
            self.spec.get(),
            "--env-preset",
            self.env_preset.get(),
            "--seed",
            str(self.seed.get()),
            "--task",
            str(self.task.get()),
        ]
        if self.can_look.get():
            args.append("--can-look")
        if self.scene_look.get():
            args.append("--scene-look")
        if self.real_look.get():
            args.append("--real-look")
        subprocess.Popen(args)

    # ------------------------------------------------------------ execution & animation
    def _run_step(self, action: int) -> tuple[bool, str]:
        p0 = self.sim.robot_pose()
        t_start = time.perf_counter()
        is_loco = action in (
            ACTION_FORWARD,
            ACTION_BACKWARD,
            ACTION_TURN_LEFT,
            ACTION_TURN_RIGHT,
            ACTION_ARC_LEFT,
            ACTION_ARC_RIGHT,
        )
        target_dur = 1.0 if (is_loco and self.sim.cfg.spec != "sim_s1_v4") else 0.20

        def _on_sub(i: int, n: int) -> None:
            self.draw_live_frame()
            self.root.update_idletasks()
            self.root.update()
            due = t_start + target_dur * (i / n)
            rem = due - time.perf_counter()
            if rem > 0.002:
                time.sleep(rem)

        cb = _on_sub if self.animate.get() else None
        self.obs, done, reason = self.sim.step(action, on_substep=cb)
        p1 = self.sim.robot_pose()
        self.last_delta = step_delta_body(p0, p1)
        return done, reason

    def act(self, action: int) -> None:
        if self.busy:
            return
        self.busy = True
        try:
            done, reason = self._run_step(action)
            self.last = ACTION_NAMES[action] + (f"  (Ende: {reason})" if done else "")
            self.draw()
        finally:
            self.busy = False

    def planner_step(self) -> None:
        if self.busy or self.sim is None or self.planner is None:
            return
        self.busy = True
        try:
            from robot.planner.contracts import CaptureState

            pos, vis = gt_percept_for_sim(self.sim)
            cip = self.sim.can_in_pusher()
            tc = int(getattr(self.planner.expert, "tc", self.sim.target_can))
            cs = CaptureState(
                pixel_target_in_pusher=bool(cip[tc]),
                pixel_any_in_pusher=bool(cip.any()),
            )
            prop = self.planner.step(pos, vis, float(self.obs["head_pan_deg"]), cs, float(self.obs["head_tilt_deg"]))
            if self.open_map is not None:
                self.open_map.update(self.oracle.look(), self.planner.pf.pose, *self.oracle.head())
            act = apply_safety_shield_v1(prop, int(self.obs["safety_bits"]))
            done, reason = self._run_step(act)
            self.planner.executed(act, 1.0)
            sg, _a0, _a1, why = self.planner.last
            self.last_planner_info = f"phase={sg.phase_tag} tc={tc} maul={sg.maul_freigabe} veto={why or '-'}"
            self.last = f"PLANER->{ACTION_NAMES[act]}" + (f" (E0!= {ACTION_NAMES[prop]})" if act != prop else "")
            if done or getattr(self.planner.expert, "done", False):
                self.last += f"  (Ende: {reason if done else 'expert_done'})"
                self.stop_auto()
            self.draw()
        finally:
            self.busy = False

    def toggle_auto(self) -> None:
        if self.auto_running:
            self.stop_auto()
        else:
            self.auto_running = True
            self.auto_btn.configure(text="Stop Auto")
            self._auto_tick()

    def stop_auto(self) -> None:
        self.auto_running = False
        if hasattr(self, "auto_btn"):
            self.auto_btn.configure(text="Auto-Play")

    def _auto_tick(self) -> None:
        if not self.auto_running:
            return
        self.planner_step()
        if self.auto_running:
            self.root.after(40, self._auto_tick)

    def nudge(self, fwd: float, yaw_deg: float) -> None:
        if self.busy:
            return
        x, y, yaw = self.sim.robot_pose()
        self.sim.set_robot_pose(x + fwd * math.cos(yaw), y + fwd * math.sin(yaw), yaw + math.radians(yaw_deg))
        self.obs = self.sim._observe(0)
        self.last = "frei bewegt"
        self.last_delta = (fwd * 100.0, 0.0, yaw_deg)
        self.draw()

    # ------------------------------------------------------------ overview camera
    def press(self, e) -> None:
        self.mx, self.my = e.x, e.y

    def drag(self, e, mode: str) -> None:
        dx, dy = e.x - self.mx, e.y - self.my
        self.mx, self.my = e.x, e.y
        c = self.ov_cam
        if mode == "orbit":
            c.azimuth -= dx * 0.4
            c.elevation = float(np.clip(c.elevation - dy * 0.4, -89, -5))
        else:
            self.follow_robot.set(False)
            az = math.radians(c.azimuth)
            s = c.distance * 0.0015
            c.lookat[0] += s * (-dx * math.sin(az) + dy * math.cos(az))
            c.lookat[1] += s * (dx * math.cos(az) + dy * math.sin(az))
        self.draw_overview()

    def wheel(self, e) -> None:
        self.ov_cam.distance = float(np.clip(self.ov_cam.distance * (0.9 if e.delta > 0 else 1.1), 0.15, 5.0))
        self.draw_overview()

    # ------------------------------------------------------------ rendering
    def draw_overview(self) -> None:
        if self.follow_robot.get() and self.sim is not None:
            rx, ry, _ = self.sim.robot_pose()
            self.ov_cam.lookat[:] = (rx, ry, 0.05)
        self.ov_r.update_scene(self.sim.data, camera=self.ov_cam)
        self.ov_img = self.ov_r.render()
        self.ov_tk = self.ImageTk.PhotoImage(self.Image.fromarray(self.ov_img))
        self.ov_lbl.configure(image=self.ov_tk)

    def draw_live_frame(self) -> None:
        """Fast mid-step render of both onboard camera and external overview during 1-s gait animation."""
        self.eye_img = self.sim.render_rgb()
        self.eye_tk = self.ImageTk.PhotoImage(self.Image.fromarray(self.eye_img))
        self.eye_lbl.configure(image=self.eye_tk)
        self.draw_overview()

    def draw_map(self) -> None:
        if self.sim is None:
            return
        from robot.map_view import render_map, snapshot_from_stack

        gt_pose = tuple(float(v) for v in self.sim.robot_pose()) if self.show_gt_map.get() else None
        gt_cans = self.sim.cans_xyz()[:, :2] if self.show_gt_map.get() else None
        pan = float(self.obs["head_pan_deg"]) if hasattr(self, "obs") and self.obs is not None else 0.0
        snap = snapshot_from_stack(self.planner, head_pan_deg=pan, gt_pose=gt_pose, gt_cans_xy=gt_cans)
        if self.open_map is not None:
            snap.extra_objects = self.open_map.circles()
        self.map_img = render_map(snap, width=OV_W, height=300)
        self.map_tk = self.ImageTk.PhotoImage(self.Image.fromarray(self.map_img))
        self.map_lbl.configure(image=self.map_tk)

    def draw(self) -> None:
        self.draw_live_frame()
        self.draw_map()
        per = np.transpose(self.obs["periph_rgb"], (1, 2, 0))
        fov = np.transpose(self.obs["fovea_rgb"], (1, 2, 0))
        per = np.kron(per, np.ones((10, 10, 1), np.uint8))  # 16 -> 160
        fov = np.kron(fov, np.ones((3, 3, 1), np.uint8))    # 48 -> 144
        gap = np.full((160, 12, 3), 240, np.uint8)
        fov = np.pad(fov, ((8, 8), (0, 0), (0, 0)), constant_values=240)
        self.ret_img = np.concatenate([per, gap, fov], 1)
        self.ret_tk = self.ImageTk.PhotoImage(self.Image.fromarray(self.ret_img))
        self.ret_lbl.configure(image=self.ret_tk)

        s = self.sim
        x, y, yaw = s.robot_pose()
        pan_gt = float(s.gt()["gt_head_pan_tilt_deg"][0])
        df, dl, dy = self.last_delta
        tc, tg = s.target_can, s.target_goal
        self.status.configure(
            text=(
                f"[{s.cfg.spec}] Aktion: {self.last}   Schritt {s.t}   "
                f"ΔSchritt=({df:+.1f}cm, {dl:+.1f}cm, {dy:+.1f}°)   "
                f"Pose=({x:+.2f}, {y:+.2f} m, {math.degrees(yaw):+.0f}°)\n"
                f"Kopf cmd_pan={s.pan:+.0f}° -> ist_pan={pan_gt:+.1f}°  tilt={s.tilt:+.1f}°   "
                f"Aufgabe {s.task_id}: Dose {tc} -> Tor {'A (-0.75)' if tg == 0 else 'B (+0.75)'}   "
                f"Safety={int(self.obs['safety_bits']):04b}   Planer: {self.last_planner_info}"
            )
        )

    def save(self) -> None:
        out = HEXAPUSH_ROOT / "results" / "sim_view"
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{self.spec.get()}_seed{self.seed.get()}_task{self.task.get()}_t{self.sim.t}_{time.strftime('%H%M%S')}"
        self.Image.fromarray(self.eye_img).save(out / f"{stem}_kopf.png")
        self.Image.fromarray(self.ov_img).save(out / f"{stem}_aussen.png")
        self.Image.fromarray(self.ret_img).save(out / f"{stem}_retina.png")
        if hasattr(self, "map_img"):
            self.Image.fromarray(self.map_img).save(out / f"{stem}_karte.png")
        self.last = f"gespeichert: {out / stem}_*.png"
        self.draw()


def main() -> None:
    ap = argparse.ArgumentParser(description="HexaPush Sim Viewer (sim_s1_v7 Außen- & Kameraansicht)")
    ap.add_argument("--spec", default="sim_s1_v7", choices=SIM_SPECS)
    ap.add_argument("--env-preset", default="real_lab", choices=("random", "real_lab"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--can-look", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--scene-look", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--real-look", action="store_true", help="Musterwaende, Moebel, Fremddosen, Kamera-Unschaerfe/JPEG")
    ap.add_argument("--foreign", type=int, default=0, choices=range(4), help="unbekannte Dinge auf dem Tisch (Dose ohne Sticker, Klotz, Tasse) und die offene Karte")
    ap.add_argument("--no-animate", action="store_true", help="Schritt direkt ohne 1-s-Zwischenbilder ausfuehren")
    ap.add_argument("--native", action="store_true", help="nur MuJoCos eigener 3D-Viewer")
    a = ap.parse_args()
    if a.native:
        native(a)
    else:
        SimViewApp(a).root.mainloop()


if __name__ == "__main__":
    main()
