"""S1: neutrale MuJoCo-Simulation des HexaPush-Dosenspiels (SPEC v0.1.1).

Aufbau (Owner: NetResearch, gemeinsam ausgefuehrt mit ProveNet):
- Tisch 1.50 x 0.80 m mit Banden, 4 Dosen (rot/gruen/blau/gelb, freie Koerper), 2 S/W-Tore an den
  schmalen Seiten (Tor A: 2x3-Schachbrett bei x = -0.75, Tor B: Zielscheibe bei x = +0.75), 0..5 Stoerobjekte.
- Roboter: Rumpf kinematisch gefuehrt (Gleitgelenke x, y und Gier-Gelenk mit Positionsreglern, so dass Banden
  und Dosen ihn physikalisch aufhalten), Beine nur sichtbar, Schieber aus zwei Federdraht-Kapseln (Trichter
  nach SPEC 1). Je Aktion (dt_step = 0.20 s) faehrt der Sollwert die Schrittweite aus SPEC 3 ab, multipliziert
  mit einem Schlupffaktor je Episode und Rauschen je Schritt.
- Kopf: Kamera am Rumpf; Pan/Tilt setzen die Kameralage direkt (SPEC 3: +-10 Grad je LOOK-Aktion, geklemmt).
- Beobachtung: 640x480-RGB-Render -> sim.retina.extract_retina_v1 -> (fovea, periph);
  safety_bits ausschliesslich ueber sim.safety_detector.SafetyTrackerV2 (safety_v2, SPEC v0.1.4; Rohbits als safety_raw).
- gt_* (Roboterpose, Dosenpositionen, Tore, Kopfwinkel, Dose im Schieber) nur fuer Auswertung / Labels.

VORLAEUFIG (bis zur Kalibrierung mit gemessenen Werten vom echten RaspClaws, siehe GEOMETRY):
Kamerahoehe/-lage, vertikales Sichtfeld, Rumpf- und Schiebermasse, Torzone (Erfolgsdefinition).
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from .retina import extract_retina_v1
from .safety_detector import (
    ACTION_LOOK_DOWN, ACTION_LOOK_HOME, ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_STOP, NUM_ACTIONS, SafetyTrackerV2,
)

SIM_SPEC_VERSION = "sim_s1_v5"          # Standard; SimConfig(spec="sim_s1_v4") gibt das alte Verhalten
SIM_SPECS = ("sim_s1_v4", "sim_s1_v5", "sim_s1_v6", "sim_s1_v7")   # v6 = v5 + Kamera/Farben; v7 = v6 + reale Gangkinematik/Pendeln/Pan
DT_STEP = 0.20                          # v4: jede Aktion 0,2 s; v5: Kopf und STOP 0,2 s
DT_LOCO_V5 = 1.00                       # v5: eine Fortbewegungsaktion = ein Gangzyklus von ~1 s (ProveNet 1ffd0e4)
TABLE_X, TABLE_Y = 0.75, 0.40          # halbe Innenmasse
CAN_R, CAN_H = 0.0375, 0.11
CAN_RGB = ((0.80, 0.12, 0.10), (0.15, 0.62, 0.20), (0.12, 0.25, 0.80), (0.92, 0.80, 0.12))
# Farben der echten Spieldosen (Live-Scans 2026-12-06: rot, hell mintgruen, himmelblau/cyan, ockergelb), geschaetzt aus
# Kamerabildern im Schieber; can_real_rgb_p mischt sie je Dose mit CAN_RGB (Benchmark-Szenen bleiben bei CAN_RGB)
CAN_REAL_RGB = ((0.80, 0.14, 0.10), (0.52, 0.86, 0.52), (0.06, 0.62, 0.86), (0.86, 0.70, 0.18))
GOAL_W, GOAL_H = 0.21, 0.15
CAN_ROLL_M = 0.0008                     # Rollwiderstand (m) der Dosen mit can_lying_p oder can_topple_p
TOPPLE_RAD_S = 10.0                     # reicht, um sie ueber die Kante zu kippen
TOPPLE_GAP_M = 0.075                    # Dosenmitte bis zur Bande
LYING_COS = math.cos(math.radians(45))  # Dosenachse mehr als 45 Grad geneigt = liegt
# Live, Deckenkamera, 2411 Vorwaertsschritte aus 231 Laeufen vor vd14 auf eine Bande zu: Abstand der Koerpermitte zur Bande (m) ->
# Anteil der Schritte, in denen er steht. Schraeg zur Bande (30 bis 50 Grad) bleibt er an der langen fast nie stehen; ob eine Dose
# im Schieber ist, macht daneben kaum etwas aus. Geprueft an vd14 bis vd16 (ProveNet wiki/20 13.13). Danach neu: kurze Bande ab
# RAIL_STEEP nur aus Schritten mehr als 16 cm neben der Tormitte (337 aus 66 Laeufen), am Tor haelt die Tafel die Draehte auf.
RAIL_GAP = (0.12, 0.155, 0.185, 0.22, 0.27)
RAIL_STAND = (((0.44, 0.44, 0.41, 0.11, 0.02), (0.12, 0.05, 0.05, 0.05, 0.01)),      # schraeg: kurze Bande, Seitenbande
              ((0.79, 0.27, 0.09, 0.09, 0.09), (0.66, 0.35, 0.20, 0.09, 0.07)))      # ab RAIL_STEEP
RAIL_STEEP = math.sin(math.radians(50))
RAIL_NEAR_M = 0.28
RAIL_TURN_BACK_M = 0.0033               # je Drehschritt mit einer Bande naeher als 26 cm vor ihm (1080 Abschnitte, 88 Laeufe)
GOALS_XY = np.array([[-TABLE_X, 0.0], [TABLE_X, 0.0]], dtype=np.float32)

# Schrittweiten je Aktion (SPEC 3): (vor m, links m, Gier Grad) im Roboterrahmen
MOTION = {
    0: (0.0, 0.0, 0.0), 1: (0.04, 0.0, 0.0), 2: (-0.04, 0.0, 0.0), 3: (0.0, 0.0, 12.0), 4: (0.0, 0.0, -12.0),
    5: (0.035, 0.0, 8.0), 6: (0.035, 0.0, -8.0), 7: (0.0, 0.025, 0.0), 8: (0.0, -0.025, 0.0),
}
# sim_s1_v5: am echten RaspClaws gemessen (ProveNet + Nutzer 2026-12-04, robot/measure_gait.py, je Aktion 3 s gehalten,
# je ein Lauf, rechts spiegelsymmetrisch angenommen): FORWARD 9,5 cm, BACKWARD 9 cm, TURN_LEFT 40 Grad,
# ARC_LEFT 6 cm + ~30 Grad -> je 1-s-Zyklus. Die Hardware hat KEINEN Seitwaertsgang: Adeept protocol.py bildet
# strafeLeft/Right auf die Drehung ab, daher ist STRAFE_* in v5 eine Drehung wie TURN_*.
MOTION_V5 = {
    0: (0.0, 0.0, 0.0), 1: (0.032, 0.0, 0.0), 2: (-0.030, 0.0, 0.0), 3: (0.0, 0.0, 13.0), 4: (0.0, 0.0, -13.0),
    5: (0.020, 0.0, 10.0), 6: (0.020, 0.0, -10.0), 7: (0.0, 0.0, 13.0), 8: (0.0, 0.0, -13.0),
}
# sim_s1_v7 (2026-12-17, tools/measure_real_kinematics.py auf train_recent: 181 echte overhead_v1-Episoden
# streng < TEST_FROM_STAMP=1797438600): reale asymmetrische Schrittweiten, unabhaengiges 3-Achsen-Rauschen,
# Episoden-Drift und alternierendes Tripod-Pendeln (gemessene lag1-Korrelation ~ -0,25 in Quer- & Gierbewegung)
# sowie reale Kopf-Pan-Kennlinie (~0,64x Befehl - 2,6 Grad).
# Mittlere Schrittweiten der Live-Laeufe mit Kreisel und Deckenkamera (Dezember 2026), fuer SimConfig.motion: Drehen laeuft nach
MOTION_LIVE = {1: (0.0344, 0.0004, 1.3), 3: (-0.0035, -0.0019, 17.4), 7: (-0.0035, -0.0019, 17.4), 4: (0.0029, -0.0007, -18.9),
               8: (0.0029, -0.0007, -18.9), 5: (0.0238, 0.0006, 3.5), 6: (0.0235, -0.0001, -6.5)}
MOTION_V7 = {
    0: (0.0, 0.0, 0.0),
    1: (0.0354, 0.0000, -1.90),
    2: (-0.0347, -0.0021, 1.90),
    3: (-0.0035, -0.0019, 16.70),
    4: (+0.0029, -0.0007, -16.20),
    5: (0.0238, 0.0006, 3.50),
    6: (0.0235, -0.0001, -6.50),
    7: (-0.0035, -0.0019, 16.70),        # STRAFE_LEFT = TURN_LEFT auf RaspClaws
    8: (+0.0029, -0.0007, -16.20),        # STRAFE_RIGHT = TURN_RIGHT auf RaspClaws
}
MOTION_V7_STEP_SD = {
    0: (0.0, 0.0, 0.0),
    1: (0.0085, 0.0046, 1.56),
    2: (0.0103, 0.0044, 1.26),
    3: (0.0040, 0.0040, 3.37),
    4: (0.0039, 0.0042, 3.41),
    5: (0.0057, 0.0036, 2.15),
    6: (0.0059, 0.0040, 3.56),
    7: (0.0040, 0.0040, 3.37),
    8: (0.0039, 0.0042, 3.41),
}
MOTION_V7_EP_SD = {
    0: (0.0, 0.0, 0.0),
    1: (0.0032, 0.0018, 0.70),
    2: (0.0041, 0.0015, 0.59),
    3: (0.0013, 0.0013, 1.48),
    4: (0.0013, 0.0013, 1.32),
    5: (0.0020, 0.0016, 0.74),
    6: (0.0021, 0.0014, 1.41),
    7: (0.0013, 0.0013, 1.48),
    8: (0.0013, 0.0013, 1.32),
}
V7_PENDULUM_SHARE = 0.60                 # Anteil von step_sd als alternierendes Tripod-Endpendeln (lag1 ~ -0,25)
V7_MIDSTEP_SWAY_M = 0.005                # seitliches Tripod-Pendeln waehrend des 1-s-Gangzyklus (+-5 mm)
V7_MIDSTEP_SWAY_DEG = 2.2                # Gier-Pendeln waehrend des 1-s-Gangzyklus (+-2,2 Grad)
V7_PAN_GAIN_RANGE = (0.60, 0.68)         # reale Kopf-Drehung / Befehl (train_all 0,62, train_recent 0,67, ps1 0,60)
V7_PAN_OFFSET_MEAN_DEG = -2.6            # reale Pan-0-Mittenablage (train_recent -2,8, test -2,6, ps1 -3,0)
V7_PAN_OFFSET_SD_DEG = 0.8
V7_PAN_STEP_SD_DEG = 1.0                 # Kopfmarker-Streuung von Schritt zu Schritt
V7_CAM_SETTLE_SD_DEG = 0.8               # leichtes Pitch-/Roll-Wackeln des 6-Bein-Rumpfs am Schrittende
PAN_LIM, TILT_MIN, TILT_MAX = 60.0, -45.0, 30.0
HOME_PAN, HOME_TILT = 0.0, 0.0            # SPEC v0.1.2: Home waagerecht
# sim_s1_v4: echter RaspClaws (ProveNet 2a5ec31, Move.py): ein LOOK_LEFT/RIGHT = 2 x 15 PWM = 15 Grad; LOOK_DOWN klemmt
# schon beim ersten Mal bei Up_Down_Min = 180 PWM (-20 PWM * 134/270 = -9.93 Grad), weiteres LOOK_DOWN bleibt dort.
PAN_STEP, TILT_DOWN = 15.0, -20.0 * 134.0 / 270.0
RAIL_H = 0.045                              # SPEC v0.1.2: Bandenhoehe


@dataclass(frozen=True)
class Geometry:
    """Robotermasse nach SPEC v0.1.2 (gemessen); cam_fovy / cam_pitch_deg aus den Kalibrierbildern geschaetzt."""
    body_len: float = 0.17               # Rumpflaenge (x)
    body_wid: float = 0.22               # Breite mit Beinen (y)
    body_core_wid: float = 0.11          # Breite ohne Beine
    body_z: tuple[float, float] = (0.012, 0.09)
    pusher_x: tuple[float, float] = (0.085, 0.175)      # Draht von Rumpfvorderkante bis Spitze (+9 cm)
    pusher_half_w: tuple[float, float] = (0.04, 0.05)   # halbe Weite am Koerper / vorne (8 / 10 cm)
    pusher_z: float = 0.032
    cam_pos: tuple[float, float, float] = (0.035, 0.0, 0.13)
    cam_fovy: float = 41.0               # Grad, vertikal; Fit an die Kalibrierbilder 2026-12-03 (= RPi-Kamera v1)
    cam_pitch_deg: float = -4.5          # Montage-Neigung bei tilt = 0 (negativ = nach unten); Fit wie oben
    cam_pivot_x: float | None = None     # Schwenkachse (x, Rumpfmitte = 0); None = Kamera dreht auf der Stelle (<= v5)


# sim_s1_v6 (NetResearch 2026-12-09, Masse vom Nutzer per Massband): Linse 4,5 cm vor der Mitte der Rumpf-Marker
# ID0/ID1, 14 cm ueber dem Tisch, Schwenkachse 3,5 cm hinter der Linse auf Linsenhoehe. Neigung / Bildwinkel: siehe
# NetResearch LOGBUCH 2026-12-09 (Kantenbilder echt gegen Sim-Zwilling): Neigung -7.5; Bildwinkel offen, 41 bis zum Kameramodus.
# sim_s1_v6 Aussehen (NetResearch 2026-12-09, scripts/hexa_real_colors.py): Farben aus den echten Kamerabildern ueber
# segmentierte Sim-Zwillinge gemessen (Median echt / Zwilling je Material, Lampenlicht, 1.3 Mio. Zellen Hintergrund,
# 0.5 Mio. Tisch, 0.17 Mio. Bande, 0.17 Mio. Tafel B): Tisch dunkler und gelbgruen, Bande leicht dunkler, Tafel-Weiss
# blaeulich-grau. Hintergrund passt schon; Dosen zu klein fuer diese Messung (CAN_REAL_RGB bleibt).
LOOK_V6 = {"table_rgb": (0.67, 0.63, 0.44), "wall_rgb": (0.84, 0.85, 0.76), "goal_white_tint": (0.80, 0.86, 0.89)}
GEOMETRY_V6 = Geometry(cam_pos=(0.045, 0.0, 0.14), cam_pivot_x=0.010, cam_pitch_deg=-7.5)


@dataclass(frozen=True)
class Randomization:
    light_diffuse: tuple[float, float] = (0.35, 0.75)
    light_temp: tuple[float, float] = (-0.08, 0.08)    # >0 warm, <0 kalt (Kamera mit Weissabgleich)
    ambient: tuple[float, float] = (0.30, 0.55)
    headlight: tuple[float, float] = (0.25, 0.55)
    shadows_p: float = 0.7
    color_jitter: float = 0.06
    table_rgb: tuple[float, float, float] = (0.86, 0.76, 0.60)   # helles Holz (Kalibrierbilder)
    wall_rgb: tuple[float, float, float] = (0.93, 0.90, 0.84)   # weisses Holz
    goal_white_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)  # Faktor auf das Tafel-Weiss (v6 siehe LOOK_V6)
    can_inside_rgb: tuple[float, float, float] = (0.72, 0.60, 0.30)  # offene Dose: Goldlack innen
    open_can_p: float = 0.0              # SPEC v0.1.3: Deckel in Dosenfarbe; >0 mischt offene Dosen bei
    # Aussehen der Dosen (NetResearch 2026-12-04, nur Optik, fuer alle Dosen gleich): echte Dosen haben farbige Baender
    # und helle Deckel. 0 = aus (Standard; dann keine Zufallszuege, Szenen wie bisher). generate --can-look setzt sie.
    can_bands_p: float = 0.0             # je Dose: Wahrscheinlichkeit fuer 1-3 Baender (Hoehe, Breite, Farbe zufaellig)
    can_light_lid_p: float = 0.0         # je Dose: Wahrscheinlichkeit fuer einen hellen Deckel (Weiss/Silber/Gold)
    can_rim_p: float = 0.0               # je Dose: grauer Metallring (~5 mm) um den farbigen Deckel, oben am Rand
                                         # (Nutzer 2026-12-06: echte Dosen haben ihn); 0 = aus, keine Zufallszuege
    can_rubber_p: float = 0.0            # je Dose: zwei schmale gelbe Gummiringe (2-3 mm, 2-3 cm vom oberen und
                                         # unteren Rand; Nutzer 2026-12-10: so sehen alle echten Dosen aus, statt der
                                         # breiten Zufallsbaender); 0 = aus, keine Zufallszuege
    # Umgebung und Tore (NetResearch 2026-12-05, nur Optik): live hielt unser Encoder Loetstation, Holztuer und nahe
    # Dosen fuer Tor B. 0 = aus (Standard; keine Zufallszuege, Szenen wie bisher). generate --scene-look setzt sie.
    clutter_p: float = 0.0               # je Szene: Wahrscheinlichkeit fuer 2-7 Stoerobjekte knapp ausserhalb der Bande
    goal_look_p: float = 0.0             # je Szene: Tor-Tafeln mit zufaelligem Weiss, Kontrast, Rahmen, Groesse +-5 %
    # Echtes Aussehen (NetResearch 2026-12-05 nach Live-Laeufen 17-31 und Nutzer): echte Bilder sind verwackelt,
    # verrauscht, farbstichig; der Hintergrund ist nah und unruhig (Leiter, Stativ, Kommode, Regale, Rollen, Fenster);
    # auf dem Tisch stehen weitere Dosen (cyan, Blech, beige). 0 / False = aus (Standard, Szenen wie bisher).
    can_real_rgb_p: float = 0.0          # je Dose: Farbe zwischen CAN_RGB und CAN_REAL_RGB (Anteil U(0.4, 1)); > 0 nimmt
                                         # Cyan aus den fremden Dosen. 0 = aus, keine Zufallszuege
    real_look_p: float = 0.0             # je Szene: gemusterte Raumwaende, nahe Moebel, 0-3 fremde Dosen auf dem Tisch
    yellow_corner_p: float = 0.0         # je Szene (Training): 1-2 gelbliche Holztischecken an ZUFAELLIGEN Ecken/Seiten
    env_preset: str = "random"           # "random" (Standard/Training) oder "real_lab" (reale Labor-Pruefumgebung)
    camera_look: bool = False            # je Bild: Bewegungsunschaerfe, Doppelbild, Defokus, Belichtung, Farbstich,
                                         # Vignette, Rauschen, JPEG (eigener Zufallsstrom, Dynamik unveraendert)
    contact_slip: bool = False           # sim_s1_v7: realer Schiebe- und Banden-Schlupf (NetResearch 884c3c1
                                         # hexa_push_motion.json: ARC mit Dose 25-51% Stall, Bande 50-98% Stall + Drift)
    rail_live: bool = False              # an der Bande wie live gemessen: Vorwaerts bleibt haeufiger stehen, Drehen davor
                                         # schiebt den Roboter zurueck (RAIL_STAND, RAIL_TURN_BACK_M)
    can_lying_p: float = 0.0             # je Dose: liegt beim Start, zufaellig gedreht (eigener Zufallsstrom, sonst gleiche
                                         # Szene). 0 = aus
    can_topple_p: float = 0.0            # je Drehschritt mit einer Dose im Schieber dicht an der Bande (TOPPLE_GAP_M): sie
                                         # kippt um. Von selbst kippt hier keine; live 3 bekannte Faelle, alle genau so, in
                                         # 1105 solchen Schritten (Untergrenze, 516 Laeufe bis 2026-12-27). 0 = aus
                                         # Eines von beiden > 0 gibt allen Dosen Rollwiderstand (CAN_ROLL_M)
    foreign: tuple[int, int] = (0, 0)    # unknown things on the table (can without a sticker, block, cup), from .. to. Own random
                                         # stream, the scene around them stays the same; (0, 0) = none. Unlike the distractors
                                         # bench.sim_obstacle.setup() leaves them on the table (ProveNet wiki/20 14.2)
    friction: tuple[float, float] = (0.25, 0.7)
    can_mass: tuple[float, float] = (0.04, 0.20)
    slip: tuple[float, float] = (0.80, 1.10)          # Schlupffaktor je Episode
    step_noise: float = 0.10                           # relatives Rauschen je Schritt
    distractors: tuple[int, int] = (0, 5)
    pixel_noise: float = 3.0                           # Std. in Grauwerten
    stale_p: float = 0.0                               # Wahrscheinlichkeit eines schwarzen Frames
    cam_fovy_jit: float = 2.0                          # +- Grad je Episode
    cam_pitch_jit: float = 2.0                         # +- Grad je Episode
    cam_height_jit: float = 0.008                      # +- m je Episode


@dataclass(frozen=True)
class SimConfig:
    geometry: Geometry = field(default_factory=Geometry)
    rand: Randomization = field(default_factory=Randomization)
    max_steps: int = 600
    spec: str = SIM_SPEC_VERSION         # "sim_s1_v5" (gemessene Gangzyklen, 1 s) oder "sim_s1_v4" (SPEC, 0,2 s)
    goal_depth: float = 0.07             # Torzone: Dosenmitte <= so weit vor der Torbande ...
    width: int = 640
    height: int = 480
    motion: dict | None = None           # sim_s1_v7: mittlere Schrittweiten, die von MOTION_V7 abweichen (z. B. MOTION_LIVE)
    render: bool = True                  # False: pure MuJoCo physics without Renderer/retina (fast state-only RL)


def goal_geoms(look=None, tint=(1.0, 1.0, 1.0)) -> str:
    """Tor A (x = -0.75): weisse A5-Tafel mit 2x3-Schachbrett (Felder 7 x 7.5 cm); Tor B (x = +0.75):
    weisse Tafel mit konzentrischer Zielscheibe. Die Tafel ist fest: Die Schieberdraehte liegen ueber der Bande und stossen
    nur hier an (Bit 2, siehe _wires_miss_rails); die Muster darauf sind nur sichtbar.
    look (je Tor, aus _goal_look): {"white": rgb, "dark": rgb, "scale": f, "frame": rgb | None}; None = Standard.
    tint: Faktor je Kanal auf das Tafel-Weiss (sim_s1_v6: echte Tafeln wirken in der Kamera blaeulich-grau)."""
    out = []
    tw = lambda c: " ".join(f"{float(v) * t:.3f}" for v, t in zip(c.split(), tint))  # noqa: E731
    std = {"white": "0.93 0.93 0.93", "dark": "0.06 0.06 0.06", "scale": 1.0, "frame": None}
    L = [dict(x, white=tw(x["white"])) for x in (look or (std, std))]
    for k, sx in ((0, -1), (1, 1)):
        x = sx * (TABLE_X - 0.002)
        f = L[k]["scale"]
        out.append(f'  <geom name="goal_{k}_board" type="box" size="0.002 {f * GOAL_W / 2:.4f} {f * GOAL_H / 2:.4f}"'
                   f' pos="{x} 0 {f * GOAL_H / 2:.4f}" rgba="{L[k]['white']} 1" contype="2" conaffinity="2"/>')
        if L[k]["frame"] is not None:
            xf, w = x - sx * 0.0035, 0.008
            for y, z, sy, sz in ((0, f * GOAL_H - w / 2, f * GOAL_W / 2, w / 2), (0, w / 2, f * GOAL_W / 2, w / 2),
                                 (f * GOAL_W / 2 - w / 2, f * GOAL_H / 2, w / 2, f * GOAL_H / 2),
                                 (-f * GOAL_W / 2 + w / 2, f * GOAL_H / 2, w / 2, f * GOAL_H / 2)):
                out.append(f'  <geom type="box" size="0.0005 {sy:.4f} {sz:.4f}" pos="{xf:.4f} {y:.4f} {z:.4f}"'
                           f' rgba="{L[k]['frame']} 1" contype="0" conaffinity="0"/>')
    f = L[0]["scale"]
    xa = -TABLE_X + 0.0045
    for r in range(2):
        for c in range(3):
            if (r + c) % 2 == 0:
                y = f * (c - 1) * GOAL_W / 3
                z = f * (GOAL_H / 4 + r * GOAL_H / 2)
                out.append(f'  <geom type="box" size="0.0005 {f * GOAL_W / 6:.4f} {f * GOAL_H / 4:.4f}" pos="{xa} {y:.4f} {z:.4f}"'
                           f' rgba="{L[0]['dark']} 1" contype="0" conaffinity="0"/>')
    f = L[1]["scale"]
    for i, (rad, dark) in enumerate(((0.07, True), (0.05, False), (0.03, True), (0.012, False))):
        xb = TABLE_X - 0.0045 - 0.0006 * i
        col = L[1]["dark"] if dark else L[1]["white"]
        out.append(f'  <geom type="cylinder" size="{f * rad:.4f} 0.0003" pos="{xb:.4f} 0 {f * GOAL_H / 2:.4f}" euler="0 1.5708 0"'
                   f' rgba="{col} 1" contype="0" conaffinity="0"/>')
    return "\n".join(out)


def _goal_look(rng):
    """Zufaelliges Aussehen beider Tor-Tafeln (Papierweiss, Druckschwaerze, optionaler Rahmen, Groesse +-5 %)."""
    look = []
    for k in range(2):
        w = rng.uniform(0.75, 1.0)
        white = np.clip(w * (1 + rng.normal(0, 0.03, 3)), 0, 1)
        dark = np.clip(rng.uniform(0.02, 0.30) * (1 + rng.normal(0, 0.1, 3)), 0, 1)
        frame = None
        if rng.random() < 0.5:     # optional schwarzer / grauer Rand; keine Farbrahmen (Nutzer 2026-12-05: die echte
            rng.random()           # Zielscheibe hat keinen pinken Rand); Zug bleibt, damit die Folge gleich lang ist
            frame = np.full(3, rng.uniform(0.05, 0.5))
        fmt = lambda c: f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"  # noqa: E731
        look.append({"white": fmt(white), "dark": fmt(dark), "scale": float(rng.uniform(0.95, 1.05)),
                     "frame": None if frame is None else fmt(frame)})
    return look


WOOD_RGB = ((0.55, 0.38, 0.20), (0.70, 0.52, 0.30), (0.40, 0.26, 0.14), (0.82, 0.70, 0.50), (0.90, 0.88, 0.84))
DEVICE_RGB = ((0.12, 0.12, 0.13), (0.45, 0.46, 0.48), (0.80, 0.80, 0.78), (0.15, 0.30, 0.65), (0.70, 0.15, 0.12),
              (0.85, 0.65, 0.15))


def _clutter(rng):
    """2-7 Stoerobjekte knapp ausserhalb der Bande (nur Optik): Holzflaechen (Tuer, Schrank), Geraete mit Knoepfen
    (Loetstation), kontrastreiche Streifenflaechen. Stehen auf Tischhoehe oder auf dem Boden."""
    out = []
    for k in range(int(rng.integers(2, 8))):
        side = int(rng.integers(4))
        if side < 2:
            x = (1 if side == 0 else -1) * rng.uniform(TABLE_X + 0.10, TABLE_X + 0.75)
            y = rng.uniform(-TABLE_Y - 0.4, TABLE_Y + 0.4)
        else:
            y = (1 if side == 2 else -1) * rng.uniform(TABLE_Y + 0.10, TABLE_Y + 0.75)
            x = rng.uniform(-TABLE_X - 0.4, TABLE_X + 0.4)
        yaw = math.atan2(-y, -x) + rng.normal(0, 0.3)
        kind = rng.choice(["panel", "device", "stripes"], p=[0.4, 0.4, 0.2])
        g = []
        if kind == "panel":
            w, h = rng.uniform(0.3, 0.9), rng.uniform(0.4, 1.4)
            z0 = -0.75 if rng.random() < 0.5 else 0.0
            c = np.clip(np.array(WOOD_RGB[int(rng.integers(len(WOOD_RGB)))]) * rng.uniform(0.8, 1.2), 0, 1)
            g.append(f'<geom type="box" size="0.02 {w / 2:.3f} {h / 2:.3f}" pos="0 0 {z0 + h / 2:.3f}" rgba="{_rgb(c, rng, 0.03)} 1"/>')
            if rng.random() < 0.6:   # Griff
                g.append(f'<geom type="box" size="0.015 0.01 0.06" pos="0.025 {rng.uniform(-w / 2.5, w / 2.5):.3f} '
                         f'{z0 + h * rng.uniform(0.3, 0.7):.3f}" rgba="{_rgb((0.7, 0.7, 0.72), rng, 0.1)} 1"/>')
        elif kind == "device":
            sx, sy, sz = rng.uniform(0.04, 0.14, 3)
            c = DEVICE_RGB[int(rng.integers(len(DEVICE_RGB)))]
            g.append(f'<geom type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}" pos="0 0 {sz:.3f}" rgba="{_rgb(c, rng, 0.05)} 1"/>')
            for _ in range(int(rng.integers(1, 5))):
                kc = DEVICE_RGB[int(rng.integers(len(DEVICE_RGB)))] if rng.random() < 0.7 else rng.uniform(0, 1, 3)
                g.append(f'<geom type="cylinder" size="{rng.uniform(0.008, 0.025):.3f} 0.006" euler="0 1.5708 0"'
                         f' pos="{sx + 0.006:.3f} {rng.uniform(-sy, sy) * 0.8:.3f} {rng.uniform(0.2, 1.8) * sz:.3f}"'
                         f' rgba="{_rgb(kc, rng, 0.05)} 1"/>')
        else:
            w, h = rng.uniform(0.15, 0.5), rng.uniform(0.15, 0.6)
            z0 = 0.0 if rng.random() < 0.6 else rng.uniform(0.1, 0.4)
            light, dark = rng.uniform(0.6, 0.95), rng.uniform(0.02, 0.3)
            g.append(f'<geom type="box" size="0.01 {w / 2:.3f} {h / 2:.3f}" pos="0 0 {z0 + h / 2:.3f}" rgba="{light:.3f} {light:.3f} {light:.3f} 1"/>')
            n, vert = int(rng.integers(2, 5)), rng.random() < 0.5
            for i in range(n):
                t = (i + 0.5) / n - 0.5
                size = f"0.0005 {w / (3 * n):.3f} {h / 2:.3f}" if vert else f"0.0005 {w / 2:.3f} {h / (3 * n):.3f}"
                pos = f"0.011 {t * w:.3f} {z0 + h / 2:.3f}" if vert else f"0.011 0 {z0 + h / 2 + t * h:.3f}"
                g.append(f'<geom type="box" size="{size}" pos="{pos}" rgba="{dark:.3f} {dark:.3f} {dark:.3f} 1"/>')
        g = [s.replace("<geom ", '<geom contype="0" conaffinity="0" ') for s in g]
        out.append(f'  <body name="clutter_{k}" pos="{x:.3f} {y:.3f} 0" euler="0 0 {yaw:.3f}">{"".join(g)}</body>')
    return out


EXTRA_CAN_RGB = ((0.10, 0.60, 0.75), (0.76, 0.76, 0.78), (0.86, 0.78, 0.60), (0.92, 0.92, 0.90), (0.55, 0.35, 0.20))
EXTRA_CAN_RGB_NO_GAME = EXTRA_CAN_RGB[1:]       # ohne Cyan: die echte Spieldose 2 ist cyan (mit can_real_rgb_p)


def _wall_textures(rng):
    """Gemusterte Raumwaende (nur bei real_look): je Wand eine eingebaute Textur mit Zufallsfarben."""
    tex, mats = [], []
    for k in range(5):
        kind = rng.choice(["checker", "gradient", "flat"], p=[0.35, 0.35, 0.3])
        def col():      # meist Holz, Grau, Weiss, Dunkel wie in den Live-Bildern; selten kraeftige Farbe
            u = rng.random()
            if u < 0.35:
                return np.clip(np.array(WOOD_RGB[int(rng.integers(len(WOOD_RGB)))]) * rng.uniform(0.6, 1.1), 0, 1)
            if u < 0.85:
                return np.clip(rng.uniform(0.05, 0.9) * (1 + rng.normal(0, 0.05, 3)), 0, 1)
            return rng.uniform(0.05, 0.85, 3)
        c1, c2 = col(), col()
        f = lambda c: f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"  # noqa: E731
        tex.append(f'<texture name="rtex{k}" type="cube" builtin="{kind}" rgb1="{f(c1)}" rgb2="{f(c2)}" width="128"'
                   f' height="128"' + (f' mark="random" random="{rng.uniform(0.0, 0.03):.3f}" markrgb="{f(col())}"'
                   if rng.random() < 0.3 else '') + '/>')
        mats.append(f'<material name="rmat{k}" texture="rtex{k}" texrepeat="{rng.uniform(1, 8):.2f} {rng.uniform(1, 8):.2f}"/>')
    return "<asset>" + "".join(tex + mats) + "</asset>"


def _furniture(rng):
    """Nahe Moebel und Dinge neben dem Tisch (nur Optik, nach den Live-Bildern): Leiter, Stativ, Kommode mit
    Schubladen, Regal mit Kisten, Rollen, helles Fenster, dunkle Luecke. Auf dem Boden (z = -0.75) oder Tischhoehe."""
    out = []
    W = lambda: _rgb(WOOD_RGB[int(rng.integers(len(WOOD_RGB)))], rng, 0.06)  # noqa: E731
    for k in range(int(rng.integers(3, 9))):
        side = int(rng.integers(4))
        d = rng.uniform(0.08, 0.9)
        if side < 2:
            x, y = (1 if side == 0 else -1) * (TABLE_X + d), rng.uniform(-TABLE_Y - 0.5, TABLE_Y + 0.5)
        else:
            x, y = rng.uniform(-TABLE_X - 0.5, TABLE_X + 0.5), (1 if side == 2 else -1) * (TABLE_Y + d)
        yaw = math.atan2(-y, -x) + rng.normal(0, 0.4)
        kind = rng.choice(["ladder", "tripod", "chest", "shelf", "rolls", "window", "void"],
                          p=[0.18, 0.14, 0.2, 0.18, 0.1, 0.1, 0.1])
        g, z0 = [], -0.75
        if kind == "ladder":
            w, h, c = rng.uniform(0.3, 0.5), rng.uniform(1.0, 1.9), W()
            for sy in (-1, 1):
                g.append(f'<geom type="box" size="0.02 0.015 {h / 2:.3f}" pos="0 {sy * w / 2:.3f} {z0 + h / 2:.3f}" rgba="{c} 1"/>')
            for z in np.arange(z0 + 0.25, z0 + h, rng.uniform(0.22, 0.3)):
                g.append(f'<geom type="box" size="0.018 {w / 2:.3f} 0.012" pos="0 0 {z:.3f}" rgba="{c} 1"/>')
        elif kind == "tripod":
            h, c = rng.uniform(0.8, 1.6), _rgb((0.78, 0.78, 0.80), rng, 0.1)
            top = z0 + h
            for a in (0, 2.1, 4.2):
                fx, fy = 0.35 * math.cos(a), 0.35 * math.sin(a)
                g.append(f'<geom type="capsule" fromto="{fx:.3f} {fy:.3f} {z0:.3f} 0 0 {top:.3f}" size="0.012" rgba="{c} 1"/>')
            g.append(f'<geom type="cylinder" size="0.03 0.15" pos="0 0 {top + 0.12:.3f}" rgba="0.1 0.1 0.1 1"/>')
        elif kind == "chest":
            w, h, dep, c = rng.uniform(0.4, 0.9), rng.uniform(0.6, 1.2), 0.2, W()
            g.append(f'<geom type="box" size="{dep:.3f} {w / 2:.3f} {h / 2:.3f}" pos="0 0 {z0 + h / 2:.3f}" rgba="{c} 1"/>')
            n = int(rng.integers(3, 6))
            for i in range(n):
                z = z0 + h * (i + 0.5) / n
                g.append(f'<geom type="box" size="0.002 {w / 2 - 0.02:.3f} 0.004" pos="{dep + 0.002:.3f} 0 {z0 + h * i / n:.3f}" rgba="0.15 0.1 0.05 1"/>')
                g.append(f'<geom type="box" size="0.01 0.06 0.008" pos="{dep + 0.01:.3f} {rng.uniform(-w / 4, w / 4):.3f} {z:.3f}" rgba="0.8 0.8 0.82 1"/>')
        elif kind == "shelf":
            w, h, c = rng.uniform(0.5, 1.2), rng.uniform(0.8, 1.8), W()
            for z in np.arange(z0 + 0.3, z0 + h, rng.uniform(0.25, 0.4)):
                g.append(f'<geom type="box" size="0.15 {w / 2:.3f} 0.01" pos="0 0 {z:.3f}" rgba="{c} 1"/>')
                for _ in range(int(rng.integers(0, 4))):
                    bx, by, bz = rng.uniform(0.04, 0.13, 3)
                    g.append(f'<geom type="box" size="{bx:.3f} {by:.3f} {bz:.3f}" pos="0 {rng.uniform(-w / 2.5, w / 2.5):.3f} {z + 0.01 + bz:.3f}"'
                             f' rgba="{_rgb(rng.uniform(0.1, 0.95, 3), rng, 0.0)} 1"/>')
        elif kind == "rolls":
            z0 = 0.0 if rng.random() < 0.5 else -0.75
            for i in range(int(rng.integers(1, 4))):
                g.append(f'<geom type="cylinder" size="0.055 0.05" pos="0 0 {z0 + 0.05 + 0.1 * i:.3f}" rgba="{_rgb((0.93, 0.93, 0.92), rng, 0.04)} 1"/>')
        elif kind == "window":
            w, h, b = rng.uniform(0.3, 1.0), rng.uniform(0.3, 0.9), rng.uniform(0.85, 1.0)
            g.append(f'<geom type="box" size="0.01 {w / 2:.3f} {h / 2:.3f}" pos="0 0 {rng.uniform(0.1, 0.6) + h / 2:.3f}" rgba="{b:.3f} {b:.3f} {b * 0.97:.3f} 1"'
                     f' material="glow"/>')
        else:
            w, h, b = rng.uniform(0.3, 1.0), rng.uniform(0.4, 1.4), rng.uniform(0.0, 0.12)
            g.append(f'<geom type="box" size="0.01 {w / 2:.3f} {h / 2:.3f}" pos="0 0 {z0 + h / 2:.3f}" rgba="{b:.3f} {b:.3f} {b:.3f} 1"/>')
        g = [t.replace("<geom ", '<geom contype="0" conaffinity="0" ') for t in g]
        out.append(f'  <body name="furn_{k}" pos="{x:.3f} {y:.3f} 0" euler="0 0 {yaw:.3f}">{"".join(g)}</body>')
    return out


def _yellow_corners_random(rng):
    """Training-Randomisierung (yellow_corner_p): 1-2 helle gelbliche Holztischecken knapp ausserhalb der Bande an
    ZUFAELLIGEN Ecken/Seiten, damit das Netz gelbes Holz hinter der Bande von echten gelben Dosen trennt, ohne eine
    feste Raum-Ecke auswendig zu lernen."""
    out = []
    corners = [(-1, 1), (-1, -1), (1, 1), (1, -1)]
    rng.shuffle(corners)
    n_c = int(rng.integers(1, 3))
    for k in range(n_c):
        sx, sy = corners[k]
        # Knapp ausserhalb der Ecke oder langen Bande
        dx = rng.uniform(0.06, 0.28)
        dy = rng.uniform(0.08, 0.28)
        x = sx * (TABLE_X + dx) if rng.random() < 0.6 else rng.uniform(-TABLE_X + 0.1, TABLE_X - 0.1)
        y = sy * (TABLE_Y + dy)
        yaw = rng.uniform(-0.35, 0.35)
        top_z = rng.uniform(0.06, 0.16)
        thick = rng.uniform(0.014, 0.028)
        w, d = rng.uniform(0.28, 0.60), rng.uniform(0.22, 0.48)
        base = np.array([rng.uniform(0.76, 0.92), rng.uniform(0.64, 0.80), rng.uniform(0.28, 0.48)])
        top_c = _rgb(base, rng, 0.04)
        leg_c = _rgb(base * rng.uniform(0.82, 0.96), rng, 0.04)
        apron_c = _rgb(base * rng.uniform(0.65, 0.85), rng, 0.04)
        g = [
            f'<geom type="box" size="{w/2:.3f} {d/2:.3f} {thick/2:.3f}" pos="0 0 {top_z:.3f}" rgba="{top_c} 1"/>',
            f'<geom type="box" size="{w/2 - 0.03:.3f} {d/2 - 0.03:.3f} 0.035" pos="0 0 {top_z - thick/2 - 0.035:.3f}" rgba="{apron_c} 1"/>',
            f'<geom type="box" size="0.028 0.028 {(top_z + 0.70)/2:.3f}" pos="{-sx * (w/2 - 0.04):.3f} {-sy * (d/2 - 0.04):.3f} {(top_z - 0.70)/2:.3f}" rgba="{leg_c} 1"/>',
        ]
        g = [t.replace("<geom ", '<geom contype="0" conaffinity="0" ') for t in g]
        out.append(f'  <body name="ycorn_{k}" pos="{x:.3f} {y:.3f} 0" euler="0 0 {yaw:.3f}">{"".join(g)}</body>')
    return out


def _real_lab_env(rng):
    """Realistische Pruefumgebung (env_preset='real_lab', NUR fuer Evaluation & Vergleichsfahrten):
    bildet die echte Labor-Umgebung aus den Live-Aufnahmen nach (insb. helle ockergelbe Nachbartisch-Ecke hinter
    (-x, +y), dunkle Holztuer/Schrank entlang -y, kuehle helle Rueckwaende hinter Tor A/B, Regal/Kommode bei -x,-y)."""
    jit = 0.02
    out = [
        # 1) Helle gelbliche Nachbartisch-Ecke hinter (-x, +y), leicht ueber Bandenhoehe (Haupt-Fehlalarm bei Gelb)
        f'  <body name="lab_yellow_desk" pos="-0.82 0.64 0" euler="0 0 0.04">'
        f'<geom contype="0" conaffinity="0" type="box" size="0.28 0.20 0.016" pos="0 0 0.115" rgba="{_rgb((0.86, 0.74, 0.42), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.25 0.17 0.035" pos="0 0 0.064" rgba="{_rgb((0.76, 0.65, 0.36), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.032 0.032 0.42" pos="0.22 -0.15 -0.32" rgba="{_rgb((0.82, 0.70, 0.38), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.032 0.032 0.42" pos="-0.22 -0.15 -0.32" rgba="{_rgb((0.78, 0.66, 0.36), rng, jit)} 1"/>'
        f'</body>',
        # 2) Dunkle Holztuer / Schrank hinter der -y-Bande (und rechts neben Tor B)
        f'  <body name="lab_wood_door" pos="0.20 -0.92 0">'
        f'<geom contype="0" conaffinity="0" type="box" size="0.85 0.03 0.90" pos="0 0 0.15" rgba="{_rgb((0.36, 0.24, 0.13), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.02 0.04 0.90" pos="0.35 0.03 0.15" rgba="{_rgb((0.22, 0.15, 0.09), rng, jit)} 1"/>'
        f'</body>',
        # 3) Holzkommode + dunkler Hintergrund hinter (-x, -y)
        f'  <body name="lab_chest_sw" pos="-1.05 -0.58 0" euler="0 0 0.25">'
        f'<geom contype="0" conaffinity="0" type="box" size="0.24 0.36 0.45" pos="0 0 -0.18" rgba="{_rgb((0.48, 0.36, 0.22), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.16 0.20 0.18" pos="0 0.12 0.36" rgba="{_rgb((0.14, 0.22, 0.36), rng, jit)} 1"/>'
        f'</body>',
        # 4) Regal / Arbeitsplatz-Struktur rechts hinter Tor B (+x, -y)
        f'  <body name="lab_shelf_ne" pos="1.15 -0.45 0">'
        f'<geom contype="0" conaffinity="0" type="box" size="0.18 0.45 0.70" pos="0 0 0.15" rgba="{_rgb((0.32, 0.23, 0.15), rng, jit)} 1"/>'
        f'<geom contype="0" conaffinity="0" type="box" size="0.19 0.44 0.015" pos="0 0 0.18" rgba="{_rgb((0.55, 0.45, 0.32), rng, jit)} 1"/>'
        f'</body>',
    ]
    return out


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _axis_quat(axis, deg):
    t = math.radians(deg) / 2
    return np.array([math.cos(t), *(math.sin(t) * np.asarray(axis, float))])


_Q_CAM0 = np.empty(4)
mujoco.mju_mat2Quat(_Q_CAM0, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float).ravel())  # Kamera blickt nach +x


def head_quat(pan_deg: float, tilt_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Pan um +z (positiv = links), Tilt um -y (negativ = nach unten), optional Roll um +x, dann Kamera-Grundlage."""
    q = _quat_mul(_axis_quat((0, 0, 1), pan_deg), _axis_quat((0, -1, 0), tilt_deg))
    if roll_deg:
        q = _quat_mul(q, _axis_quat((1, 0, 0), roll_deg))
    return _quat_mul(q, _Q_CAM0)


BAND_RGB = ((0.95, 0.85, 0.15), (0.95, 0.95, 0.92), (0.78, 0.66, 0.30), (0.08, 0.08, 0.08), (0.75, 0.75, 0.78))
RUBBER_RGB = (0.95, 0.80, 0.12)
LID_RGB = ((0.92, 0.92, 0.90), (0.75, 0.75, 0.78), (0.78, 0.66, 0.30))


def _can_look(rng, R, body_rgb, jit):
    """Zusatz-Geoms (nur Optik) fuer eine Dose: Baender als duenne Ringe knapp ueber der Mantelflaeche."""
    out = []
    if R.can_bands_p > 0 and rng.random() < R.can_bands_p:
        for _ in range(int(rng.integers(1, 4))):
            w = rng.uniform(0.004, 0.02)
            z = rng.uniform(-CAN_H / 2 + w, CAN_H / 2 - w)
            c = BAND_RGB[int(rng.integers(len(BAND_RGB)))] if rng.random() < 0.8 else rng.uniform(0.05, 0.95, 3)
            out.append(f'<geom type="cylinder" size="{CAN_R + 0.0008:.4f} {w / 2:.4f}" pos="0 0 {z:.4f}"'
                       f' rgba="{_rgb(c, rng, jit)} 1" contype="0" conaffinity="0" mass="0"/>')
    if R.can_rubber_p > 0 and rng.random() < R.can_rubber_p:
        c = _rgb(RUBBER_RGB, rng, jit)
        for sgn in (1, -1):
            w, off = rng.uniform(0.002, 0.003), rng.uniform(0.02, 0.03)
            out.append(f'<geom type="cylinder" size="{CAN_R + 0.0008:.4f} {w / 2:.4f}" pos="0 0 {sgn * (CAN_H / 2 - off):.4f}"'
                       f' rgba="{c} 1" contype="0" conaffinity="0" mass="0"/>')
    lid = None
    if R.can_light_lid_p > 0 and rng.random() < R.can_light_lid_p:
        lid = _rgb(LID_RGB[int(rng.integers(len(LID_RGB)))], rng, jit)
    rim = False
    if R.can_rim_p > 0 and rng.random() < R.can_rim_p:
        rim = True                       # Metall oben: Ring auf dem Deckelrand + schmaler Streifen am Mantel
        g = rng.uniform(0.5, 0.82)
        c = _rgb((g, g, g * rng.uniform(0.95, 1.05)), rng, jit)
        hh = rng.uniform(0.0015, 0.003)
        out.append(f'<geom type="cylinder" size="{CAN_R:.4f} 0.0004" pos="0 0 {CAN_H / 2:.4f}"'
                   f' rgba="{c} 1" contype="0" conaffinity="0" mass="0"/>')
        out.append(f'<geom type="cylinder" size="{CAN_R + 0.0008:.4f} {hh:.4f}" pos="0 0 {CAN_H / 2 - hh:.4f}"'
                   f' rgba="{c} 1" contype="0" conaffinity="0" mass="0"/>')
    return out, lid, rim


def _rgb(c, rng, jit):
    """Farbjitter: Helligkeit (Std jit) und schwacher Farbton (Std jit/3), damit Holz nicht rosa wird."""
    c = np.clip(np.asarray(c) * (1 + rng.normal(0, jit)) + rng.normal(0, jit / 3, 3), 0, 1)
    return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}"


def _free(rng, placed, r, margin=0.03, tries=400, avoid_goals=True):
    for _ in range(tries):
        x = rng.uniform(-TABLE_X + r + margin, TABLE_X - r - margin)
        y = rng.uniform(-TABLE_Y + r + margin, TABLE_Y - r - margin)
        if avoid_goals and abs(x) > TABLE_X - 0.18 and abs(y) < GOAL_W / 2 + 0.06:
            continue
        if all(math.hypot(x - px, y - py) > r + pr + 0.03 for px, py, pr in placed):
            placed.append((x, y, r))
            return x, y
    raise RuntimeError("Keine freie Startposition gefunden")


def build_scene(rng: np.random.Generator, cfg: SimConfig):
    """Erzeugt ein zufaelliges MJCF (Domain Randomization) -> (xml, assets, Startzustand)."""
    g, R = cfg.geometry, cfg.rand
    jit = R.color_jitter
    temp = rng.uniform(*R.light_temp)
    dif = rng.uniform(*R.light_diffuse)
    light = np.clip(dif * np.array([1 + temp, 1.0, 1 - temp]), 0, 1.2)
    amb = rng.uniform(*R.ambient)
    hl = rng.uniform(*R.headlight)                       # Licht aus Kamerarichtung (senkrechte Flaechen)
    el, az = rng.uniform(0.35, 1.2), rng.uniform(-math.pi, math.pi)   # schraeges Fuell-/Fensterlicht
    fdir = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    fr = rng.uniform(*R.friction)
    placed = []
    rx, ry = _free(rng, placed, 0.16, avoid_goals=False)
    ryaw = rng.uniform(-math.pi, math.pi)
    cans = [(*_free(rng, placed, CAN_R + 0.01), rng.uniform(*R.can_mass)) for _ in range(4)]
    nd = int(rng.integers(R.distractors[0], R.distractors[1] + 1))
    dis = []
    for k in range(nd):
        kind = rng.choice(["box", "cylinder"])
        s = rng.uniform(0.02, 0.05)
        hgt = rng.uniform(0.03, 0.10)
        x, y = _free(rng, placed, s * 1.42)
        grey = rng.uniform(0.1, 0.9)
        base = np.array([grey, grey * rng.uniform(0.85, 1.0), grey * rng.uniform(0.7, 1.0)])  # neutral/braeunlich
        dis.append((kind, s, hgt, x, y, rng.uniform(0, math.pi), base))

    shadows = "true" if rng.random() < R.shadows_p else "false"
    hw = RAIL_H / 2
    lines = [f"""<mujoco model="hexapush_s1">
 <compiler angle="radian"/>
 <option timestep="0.002" integrator="implicitfast"/>
 <visual><global offwidth="{cfg.width}" offheight="{cfg.height}"/><quality shadowsize="2048"/>
  <headlight ambient="{amb:.3f} {amb:.3f} {amb:.3f}" diffuse="{hl:.3f} {hl:.3f} {hl:.3f}" specular="0 0 0"/></visual>
 <worldbody>
  <light name="top" pos="{rng.uniform(-0.5, 0.5):.2f} {rng.uniform(-0.4, 0.4):.2f} 1.8" dir="0 0 -1" diffuse="{light[0]:.3f} {light[1]:.3f} {light[2]:.3f}" specular="0.1 0.1 0.1" castshadow="{shadows}" cutoff="80"/>
  <light name="fill" pos="0 0 2.5" dir="{fdir[0]:.3f} {fdir[1]:.3f} {fdir[2]:.3f}" directional="true" diffuse="{0.5 * light[0]:.3f} {0.5 * light[1]:.3f} {0.5 * light[2]:.3f}" specular="0 0 0" castshadow="false"/>
  <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 -0.75" rgba="{_rgb((0.25, 0.22, 0.2), rng, 0.05)} 1" contype="0" conaffinity="0"/>
  <geom name="room_back" type="box" size="0.02 3 1.2" pos="2.2 0 0.4" rgba="{_rgb(rng.uniform(0.3, 0.75, 3), rng, 0.0)} 1" contype="0" conaffinity="0"/>
  <geom name="room_front" type="box" size="0.02 3 1.2" pos="-2.2 0 0.4" rgba="{_rgb(rng.uniform(0.3, 0.75, 3), rng, 0.0)} 1" contype="0" conaffinity="0"/>
  <geom name="room_l" type="box" size="3 0.02 1.2" pos="0 1.8 0.4" rgba="{_rgb(rng.uniform(0.3, 0.75, 3), rng, 0.0)} 1" contype="0" conaffinity="0"/>
  <geom name="room_r" type="box" size="3 0.02 1.2" pos="0 -1.8 0.4" rgba="{_rgb(rng.uniform(0.3, 0.75, 3), rng, 0.0)} 1" contype="0" conaffinity="0"/>
  <geom name="table" type="box" size="{TABLE_X + 0.05} {TABLE_Y + 0.05} 0.02" pos="0 0 -0.02" rgba="{_rgb(R.table_rgb, rng, jit)} 1" friction="{fr:.3f} 0.005 0.0001"/>
  <geom name="wall_n" type="box" size="{TABLE_X + 0.02} 0.01 {hw}" pos="0 {TABLE_Y + 0.01} {hw}" rgba="{_rgb(R.wall_rgb, rng, jit)} 1"/>
  <geom name="wall_s" type="box" size="{TABLE_X + 0.02} 0.01 {hw}" pos="0 {-TABLE_Y - 0.01} {hw}" rgba="{_rgb(R.wall_rgb, rng, jit)} 1"/>
  <geom name="wall_w" type="box" size="0.01 {TABLE_Y} {hw}" pos="{-TABLE_X - 0.01} 0 {hw}" rgba="{_rgb(R.wall_rgb, rng, jit)} 1"/>
  <geom name="wall_e" type="box" size="0.01 {TABLE_Y} {hw}" pos="{TABLE_X + 0.01} 0 {hw}" rgba="{_rgb(R.wall_rgb, rng, jit)} 1"/>"""]
    lines.append(goal_geoms(tint=R.goal_white_tint))
    if R.env_preset != "real_lab":
        for k in range(int(rng.integers(3, 9))):
            ang = rng.uniform(-math.pi, math.pi)
            rad = rng.uniform(1.2, 1.9)
            sz = rng.uniform(0.1, 0.4, 3)
            lines.append(f'  <geom name="room_obj_{k}" type="box" size="{sz[0]:.2f} {sz[1]:.2f} {sz[2]:.2f}"'
                         f' pos="{rad * math.cos(ang):.2f} {rad * math.sin(ang):.2f} {sz[2] - 0.2:.2f}"'
                         f' rgba="{_rgb(rng.uniform(0.1, 0.9, 3), rng, 0.0)} 1" contype="0" conaffinity="0"/>')
    for i, (x, y, m) in enumerate(cans):
        base = CAN_RGB[i]
        if R.can_real_rgb_p > 0 and rng.random() < R.can_real_rgb_p:
            u = 1.0 if R.env_preset == "real_lab" else rng.uniform(0.4, 1.0)
            base = tuple((1 - u) * a + u * b for a, b in zip(CAN_RGB[i], CAN_REAL_RGB[i]))
        body_rgb = _rgb(base, rng, jit)
        lid_rgb = _rgb(R.can_inside_rgb, rng, jit) if rng.random() < R.open_can_p else body_rgb
        bands, light_lid, rim = _can_look(rng, R, body_rgb, jit)
        lid_rgb = light_lid or lid_rgb
        lid_r = CAN_R - 0.005 if rim else CAN_R - 0.003
        lines.append(f'  <body name="can_{i}" pos="{x:.4f} {y:.4f} {CAN_H / 2}"><freejoint/>'
                     f'<geom type="cylinder" size="{CAN_R} {CAN_H / 2}" mass="{m:.3f}" rgba="{body_rgb} 1"'
                     f' friction="{fr:.3f} 0.005 0.0001"/>'
                     f'<geom type="cylinder" size="{lid_r:.4f} 0.0005" pos="0 0 {CAN_H / 2}" rgba="{lid_rgb} 1"'
                     f' contype="0" conaffinity="0" mass="0"/>{"".join(bands)}</body>')
    for k, (kind, s, hgt, x, y, yaw, base) in enumerate(dis):
        size = f"{s:.3f} {hgt / 2:.3f}" if kind == "cylinder" else f"{s:.3f} {s * rng.uniform(0.5, 1.0):.3f} {hgt / 2:.3f}"
        lines.append(f'  <body name="dis_{k}" pos="{x:.4f} {y:.4f} {hgt / 2:.3f}" euler="0 0 {yaw:.3f}"><freejoint/>'
                     f'<geom type="{kind}" size="{size}" mass="{rng.uniform(0.05, 0.3):.3f}" rgba="{_rgb(base, rng, 0.02)} 1"'
                     f' friction="{fr:.3f} 0.005 0.0001"/></body>')
    bl, bw = g.body_len / 2, g.body_wid / 2
    z0, z1 = g.body_z
    (px0, px1), (hw0, hw1) = g.pusher_x, g.pusher_half_w
    legs = []
    for sx in (-1, 0, 1):
        for sy in (-1, 1):
            x = sx * 0.06
            legs.append(f'<geom type="capsule" fromto="{x} {sy * 0.05} 0.06 {x + sx * 0.02} {sy * (bw - 0.005)} 0.005"'
                        f' size="0.008" rgba="0.12 0.12 0.14 1" contype="0" conaffinity="0"/>')
    lines.append(f"""  <body name="base" pos="0 0 0">
   <joint name="rx" type="slide" axis="1 0 0" armature="0.05"/>
   <joint name="ry" type="slide" axis="0 1 0" armature="0.05"/>
   <joint name="ryaw" type="hinge" axis="0 0 1" armature="0.005"/>
   <geom name="body" type="box" size="{bl} {g.body_core_wid / 2} {(z1 - z0) / 2}" pos="0 0 {(z0 + z1) / 2}" mass="1.2" rgba="0.10 0.11 0.14 1"/>
   <geom name="body_legs" type="box" size="{bl - 0.02} {bw} 0.02" pos="0 0 {z0 + 0.02}" mass="0.1" rgba="0 0 0 0"/>
   <geom name="board" type="box" size="0.05 0.04 0.004" pos="0 0 {z1 + 0.004}" rgba="0.1 0.3 0.6 1" contype="0" conaffinity="0"/>
   <geom name="head" type="box" size="0.02 0.035 0.02" pos="{g.cam_pos[0] - 0.02} 0 {g.cam_pos[2]}" rgba="0.15 0.15 0.17 1" contype="0" conaffinity="0"/>
   {" ".join(legs)}
   <geom name="wire_l" type="capsule" fromto="{px0} {hw0} {g.pusher_z} {px1} {hw1} {g.pusher_z}" size="0.0025" mass="0.01" rgba="0.75 0.75 0.78 1"/>
   <geom name="wire_r" type="capsule" fromto="{px0} {-hw0} {g.pusher_z} {px1} {-hw1} {g.pusher_z}" size="0.0025" mass="0.01" rgba="0.75 0.75 0.78 1"/>
   <camera name="eye" pos="{g.cam_pos[0]} {g.cam_pos[1]} {g.cam_pos[2] + rng.uniform(-R.cam_height_jit, R.cam_height_jit):.4f}" fovy="{g.cam_fovy + rng.uniform(-R.cam_fovy_jit, R.cam_fovy_jit):.2f}"/>
  </body>
 </worldbody>
 <contact><exclude body1="world" body2="base"/></contact>
 <actuator>
  <position name="ax" joint="rx" kp="3000" kv="130"/>
  <position name="ay" joint="ry" kp="3000" kv="130"/>
  <position name="ayaw" joint="ryaw" kp="60" kv="2"/>
 </actuator>
</mujoco>""")
    # Umgebung und Tore (nur wenn eingeschaltet; die Zuege kommen nach allen anderen, Szenen sonst unveraendert)
    if R.goal_look_p > 0 and rng.random() < R.goal_look_p:
        lines[1] = goal_geoms(_goal_look(rng), tint=R.goal_white_tint)
    if R.env_preset == "real_lab":
        # Kuehle helle Laborwaende (AWB unter warmer Tischlampe) + echte Nachbar-Geometrie inkl. gelber Tischecke (-x,+y)
        for nm, col in (("room_back", (0.76, 0.88, 0.92)), ("room_front", (0.78, 0.89, 0.93)),
                        ("room_l", (0.74, 0.86, 0.90)), ("room_r", (0.38, 0.28, 0.18))):
            lines[0] = re.sub(rf'(name="{nm}" [^>]*?)rgba="[^"]*"', rf'\1rgba="{_rgb(col, rng, 0.015)} 1"', lines[0])
        lines[1:1] = _real_lab_env(rng)
    else:
        if R.clutter_p > 0 and rng.random() < R.clutter_p:
            lines[1:1] = _clutter(rng)
        if R.real_look_p > 0 and rng.random() < R.real_look_p:
            lines[0] = lines[0].replace(' <worldbody>', ' ' + _wall_textures(rng).replace('</asset>',
                                        '<material name="glow" emission="0.8"/></asset>') + '\n <worldbody>')
            for k, nm in enumerate(("room_back", "room_front", "room_l", "room_r")):
                lines[0] = re.sub(rf'(name="{nm}" [^>]*?)rgba="[^"]*"', rf'\1material="rmat{k}"', lines[0])
            lines[1:1] = _furniture(rng)
            for k in range(int(rng.integers(0, 4))):      # fremde Dosen auf dem Tisch (cyan, Blech, beige, weiss, braun)
                x, y = _free(rng, placed, CAN_R + 0.01)
                xc = EXTRA_CAN_RGB_NO_GAME if R.can_real_rgb_p > 0 else EXTRA_CAN_RGB
                c = _rgb(xc[int(rng.integers(len(xc)))], rng, jit)
                h = rng.uniform(0.07, 0.12)
                lines.insert(2, f'  <body name="xcan_{k}" pos="{x:.4f} {y:.4f} {h / 2:.4f}"><freejoint/>'
                                f'<geom type="cylinder" size="{CAN_R * rng.uniform(0.85, 1.1):.4f} {h / 2:.4f}" mass="0.1"'
                                f' rgba="{c} 1" friction="{fr:.3f} 0.005 0.0001"/></body>')
        if R.yellow_corner_p > 0 and rng.random() < R.yellow_corner_p:
            lines[1:1] = _yellow_corners_random(rng)
    # Kontakte mit dem Tisch (world) sind fuer den Rumpf ausgeschlossen; Banden sind ebenfalls world-Geoms,
    # daher eigene Bandenkontakte ueber einen separaten Koerper (siehe _wall_body unten).
    xml = "\n".join(lines)
    xml = xml.replace('<geom name="wall_', '<geom class_="wall" name="wall_')
    start = {"robot": (rx, ry, ryaw), "n_distractors": nd}
    return _walls_as_body(xml), {}, start


FOREIGN_KINDS = ("can", "block", "cup")


def _foreign(rng, n: tuple[int, int]) -> list[dict]:
    """Randomization.foreign: what the unknown things are; radius: of the circle around them on the table (m)."""
    out = []
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        kind = FOREIGN_KINDS[int(rng.integers(len(FOREIGN_KINDS)))]
        half = None
        if kind == "can":                                # as large as ours, tin, white or brown
            r, h, colors = CAN_R * rng.uniform(0.85, 1.1), rng.uniform(0.07, 0.12), EXTRA_CAN_RGB_NO_GAME
        elif kind == "cup":
            r, h, colors = rng.uniform(0.035, 0.045), rng.uniform(0.08, 0.11), DEVICE_RGB
        else:
            half = rng.uniform(0.02, 0.045, 2)
            r, h, colors = float(np.hypot(*half)), rng.uniform(0.04, 0.10), WOOD_RGB + DEVICE_RGB
        rgb = tuple(np.clip(np.array(colors[int(rng.integers(len(colors)))]) + rng.normal(0, 0.03, 3), 0, 1))
        out.append(dict(kind=kind, radius=float(r), height=float(h), half=half, rgb=rgb, mass=rng.uniform(0.04, 0.25)))
    return out


def _foreign_xml(k: int, f: dict) -> str:
    r, h = f["radius"], f["height"]
    rgba = " ".join(f"{c:.3f}" for c in f["rgb"]) + " 1"
    look = 'contype="0" conaffinity="0" mass="0"'
    solid = f'mass="{f["mass"]:.3f}" rgba="{rgba}" friction="0.5 0.005 0.0001"'
    if f["kind"] == "block":
        geoms = f'<geom type="box" size="{f["half"][0]:.4f} {f["half"][1]:.4f} {h / 2:.4f}" {solid}/>'
    else:
        geoms = f'<geom type="cylinder" size="{r:.4f} {h / 2:.4f}" {solid}/>'
    if f["kind"] == "cup":                               # dark inside, and a handle
        geoms += (f'<geom type="cylinder" size="{r - 0.004:.4f} 0.0005" pos="0 0 {h / 2:.4f}" rgba="0.1 0.08 0.06 1" {look}/>'
                  f'<geom type="box" size="0.012 0.004 {h / 4:.4f}" pos="{r + 0.01:.4f} 0 0" rgba="{rgba}" {look}/>')
    return f'  <body name="foreign_{k}" pos="{3 + 0.3 * k:.1f} 2.5 -0.7"><freejoint/>{geoms}</body>\n'


def _walls_as_body(xml: str) -> str:
    """Banden und Tortafeln in einen statischen Koerper verschieben, damit nur der Tischkontakt des Rumpfs ausgeschlossen ist."""
    out, walls, i = [], [], None
    for line in xml.split("\n"):
        if 'class_="wall"' in line or 'name="goal_0_board"' in line or 'name="goal_1_board"' in line:
            i = len(out) if 'name="goal_0_board"' in line else i
            walls.append(line.replace(' class_="wall"', ""))
        else:
            out.append(line)
    out[i:i] = ['  <body name="walls">'] + walls + ["  </body>"]
    return "\n".join(out)


class HexaPushSim:
    """Eine Episode je reset(); step(action) fuehrt eine Aktion ueber dt_step = 0.20 s aus."""

    def __init__(self, cfg: SimConfig | None = None, seed: int = 0):
        self.cfg = cfg or SimConfig()
        assert self.cfg.spec in SIM_SPECS, self.cfg.spec
        if self.cfg.spec in ("sim_s1_v6", "sim_s1_v7") and self.cfg.geometry == Geometry():   # v6/v7: gemessene Kamera
            self.cfg = replace(self.cfg, geometry=GEOMETRY_V6)
        if self.cfg.spec in ("sim_s1_v6", "sim_s1_v7"):     # v6/v7: gemessene Farben, wo noch v5-Standards stehen
            d0, R = Randomization(), self.cfg.rand
            upd = {k: v for k, v in LOOK_V6.items() if getattr(R, k) == getattr(d0, k)}
            if upd:
                self.cfg = replace(self.cfg, rand=replace(R, **upd))
        self.rng = np.random.default_rng(seed)
        self.cam_rng = np.random.default_rng([seed, 7919])     # eigener Strom fuer camera_look (Dynamik bleibt gleich)
        self.v7_rng = np.random.default_rng([seed, 104729])    # eigener Strom fuer v7-Kinematik (gleiche Start-Szenen wie v6)
        self.lie_rng = np.random.default_rng([seed, 15485863])  # eigener Strom fuer can_lying_p, can_topple_p
        self.foreign_rng = np.random.default_rng([seed, 32452843])      # own stream for foreign
        self.foreign: list[dict] = []
        self._last_a = 0
        self.renderer = None
        self.model = None

    # ---------------------------------------------------------------- Aufbau
    def reset(self, task_id: int | None = None) -> dict:
        xml, assets, start = build_scene(self.rng, self.cfg)
        self.foreign = _foreign(self.foreign_rng, self.cfg.rand.foreign) if self.cfg.rand.foreign[1] > 0 else []
        if self.foreign:
            at = xml.index('  <body name="base"')
            xml = xml[:at] + "".join(_foreign_xml(k, f) for k, f in enumerate(self.foreign)) + xml[at:]
        self.model = mujoco.MjModel.from_xml_string(xml, assets)
        # Nahe Clipping-Ebene auf 5 mm (Standard 1 % der Modellausdehnung waere hier ~11 cm und schnitte
        # Dosen im Schieber und die Drahtbuegel weg)
        self.model.vis.map.znear = 0.005 / self.model.stat.extent
        self.data = mujoco.MjData(self.model)
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.cfg.render:
            self.renderer = mujoco.Renderer(self.model, self.cfg.height, self.cfg.width)
        m = self.model
        self.cam = m.camera("eye").id
        self.j = {n: m.joint(n).qposadr[0] for n in ("rx", "ry", "ryaw")}
        self.can_adr = [m.joint(m.body(f"can_{i}").jntadr[0]).qposadr[0] for i in range(4)]
        rx, ry, ryaw = start["robot"]
        self.data.qpos[[self.j["rx"], self.j["ry"], self.j["ryaw"]]] = rx, ry, ryaw
        self.data.ctrl[:] = rx, ry, ryaw
        self._wires_miss_rails()
        if self.cfg.rand.can_lying_p > 0 or self.cfg.rand.can_topple_p > 0:
            for i in range(4):
                k = m.body(f"can_{i}").geomadr[0]
                m.geom_condim[k] = 6                      # only then MuJoCo looks at the rolling friction
                m.geom_friction[k][2] = CAN_ROLL_M
            self.lay_cans()
        self.place_foreign()
        mujoco.mj_forward(m, self.data)
        for _ in range(100):                         # Dosen setzen sich
            mujoco.mj_step(m, self.data)
        self.task_id = int(self.rng.integers(0, 8)) if task_id is None else int(task_id)
        self.target_can, self.target_goal = self.task_id // 2, self.task_id % 2
        self.slip = self.rng.uniform(*self.cfg.rand.slip)
        j = self.cfg.rand.cam_pitch_jit
        self.pitch = self.cfg.geometry.cam_pitch_deg + self.rng.uniform(-j, j)
        self.pan, self.tilt = HOME_PAN, HOME_TILT
        self.pan_actual = HOME_PAN
        self._cam_pitch_step = 0.0
        self._cam_roll_step = 0.0
        self._wobble_phase = 1.0
        self._ep_bias: dict[int, tuple[float, float, float]] = {}
        self._pan_gain = 1.0
        self._pan_offset = 0.0
        if self.cfg.spec == "sim_s1_v7":
            v = self.v7_rng
            self._wobble_phase = 1.0 if v.random() < 0.5 else -1.0
            for a, esd in MOTION_V7_EP_SD.items():
                self._ep_bias[a] = (
                    float(v.normal(0.0, esd[0])) if esd[0] > 0 else 0.0,
                    float(v.normal(0.0, esd[1])) if esd[1] > 0 else 0.0,
                    float(v.normal(0.0, esd[2])) if esd[2] > 0 else 0.0,
                )
            self._pan_gain = float(v.uniform(*V7_PAN_GAIN_RANGE))
            self._pan_offset = float(v.normal(V7_PAN_OFFSET_MEAN_DEG, V7_PAN_OFFSET_SD_DEG))
            self.pan_actual = self._sample_pan_actual(jitter=False)
        self.t = 0
        self.time_sec = 0.0
        self.n_distractors = start["n_distractors"]
        self.tracker = SafetyTrackerV2()
        self.tracker.reset()
        if self.cfg.rand.camera_look:                # je Episode: Belichtung, Gamma, Farbstich, Kontrast, Vignette ...
            c = self.cam_rng
            self.cam_look = {"gain": c.uniform(0.75, 1.35), "gamma": c.uniform(0.8, 1.25),
                             "cast": 1 + c.normal(0, 0.06, 3), "contrast": c.uniform(0.7, 1.0),
                             "vignette": c.uniform(0.0, 0.4), "noise": c.uniform(2.0, 7.0),
                             "jpeg": int(c.integers(30, 90)) if c.random() < 0.7 else None,
                             "defocus": c.uniform(0.0, 1.2)}
        return self._observe(ACTION_STOP)

    def _wires_miss_rails(self) -> None:
        """The pusher wires (bit 2) meet cans, the goal boards and other things on the table, not the rails: they are above them. Before,
        their tips held the robot 17.7 cm from every rail; live it gets as close as 11 cm (ProveNet wiki/20 13.13). The body still stops there."""
        m = self.model
        walls, wires = m.body("walls").id, {m.geom(w).id for w in ("wire_l", "wire_r")}
        for k in np.flatnonzero(m.geom_contype == 1):
            m.geom_contype[k] = m.geom_conaffinity[k] = 2 if k in wires else 1 if m.geom_bodyid[k] == walls else 3

    def lay_cans(self) -> None:
        """can_lying_p: lay some cans down where they stand, if they fit there."""
        if self.cfg.rand.can_lying_p <= 0:
            return
        m, q, v = self.model, self.data.qpos, self.lie_rng
        half = math.hypot(CAN_H / 2, CAN_R)
        rx, ry = q[self.j["rx"]], q[self.j["ry"]]
        others = [m.joint(b).qposadr[0] for b in range(m.njnt) if m.jnt_type[b] == mujoco.mjtJoint.mjJNT_FREE]
        for i, a in enumerate(self.can_adr):
            lies, yaw, spin = v.random() < self.cfg.rand.can_lying_p, v.uniform(-math.pi, math.pi), v.uniform(-math.pi, math.pi)
            x, y = q[a:a + 2]
            near = [math.hypot(x - q[b], y - q[b + 1]) for b in others if b != a]
            if not lies or min(near, default=9) < half + 0.045 or math.hypot(x - rx, y - ry) < half + 0.16:
                continue
            q[a:a + 2] = np.clip(x, -TABLE_X + half, TABLE_X - half), np.clip(y, -TABLE_Y + half, TABLE_Y - half)
            q[a + 2] = CAN_R + 0.001
            up, turn, roll = (_axis_quat(ax, d) for ax, d in (((0, 1, 0), 90.0), ((0, 0, 1), math.degrees(yaw)), ((0, 0, 1), math.degrees(spin))))
            q[a + 3:a + 7] = _quat_mul(_quat_mul(turn, up), roll)

    def place_foreign(self) -> None:
        """foreign: put the unknown things where the table is free now: not in the robot or a can it holds, not in front of a goal."""
        q, v = self.data.qpos, self.foreign_rng
        taken = [(*self.robot_pose()[:2], 0.20)] + [(*xy, 0.07) for xy in self.cans_xyz()[:, :2]] if self.foreign else []
        for k, f in enumerate(self.foreign):
            a = self._foreign_adr(k)
            q[a:a + 3], yaw = (3 + 0.3 * k, 2.5, -0.7), v.uniform(-math.pi, math.pi)
            try:
                x, y = _free(v, taken, f["radius"])
            except RuntimeError:                         # no room left: it stays away
                continue
            q[a:a + 7] = (x, y, f["height"] / 2, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))

    def _foreign_adr(self, k: int) -> int:
        return self.model.joint(self.model.body(f"foreign_{k}").jntadr[0]).qposadr[0]

    def foreign_things(self) -> list[dict]:
        """The unknown things on the table: kind, xy, radius, height, rgb."""
        at = [self.data.qpos[self._foreign_adr(k):][:3] for k in range(len(self.foreign))]
        return [dict(kind=f["kind"], xy=p[:2].copy(), radius=f["radius"], height=f["height"], rgb=f["rgb"])
                for f, p in zip(self.foreign, at) if p[2] > -0.05]

    def _free_wires(self) -> None:
        """A can that lies across does not fit between the stiff wires here and would stay at their tips, 20 cm ahead. Live it
        lies 13 to 15 cm ahead (three runs): the wires give way or slip under it. So such a can does not touch them."""
        yaw, lying = self.robot_pose()[2], self.cans_lying()
        for i, a in enumerate(self.can_adr):
            w, x, y, z = self.data.qpos[a + 3:a + 7]
            ax, ay = 2 * (x * z + w * y), 2 * (y * z - w * x)            # axis of the can on the table
            across = abs(-math.sin(yaw) * ax + math.cos(yaw) * ay) > 0.5
            k = self.model.body(f"can_{i}").geomadr[0]
            self.model.geom_contype[k] = self.model.geom_conaffinity[k] = 1 if lying[i] and across else 3

    def _topple(self, a: int) -> None:
        """can_topple_p: the pusher drags the can along the rail while turning, and it falls over that way."""
        c, lying, yaw = self.cans_xyz(), self.cans_lying(), self.robot_pose()[2]
        for i in np.flatnonzero(self.can_in_pusher() & ~lying):
            gap = np.array([TABLE_X - abs(c[i, 0]), TABLE_Y - abs(c[i, 1])])
            if gap.min() > TOPPLE_GAP_M or self.lie_rng.random() >= self.cfg.rand.can_topple_p:
                continue
            way = (1.0 if a in (3, 7) else -1.0) * np.array([-math.sin(yaw), math.cos(yaw)])     # of the pusher
            way[int(np.argmin(gap))] = 0.0                  # along the rail
            way /= max(float(np.hypot(*way)), 1e-6)
            w = TOPPLE_RAD_S * np.array([-way[1], way[0], 0.0])
            v = self.model.joint(self.model.body(f"can_{i}").jntadr[0]).dofadr[0]
            self.data.qvel[v:v + 3] = np.cross(w, [0, 0, CAN_H / 2])
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, self.data.qpos[self.can_adr[i] + 3:self.can_adr[i] + 7])
            self.data.qvel[v + 3:v + 6] = R.reshape(3, 3).T @ w          # MuJoCo wants it in the frame of the can

    def cans_lying(self) -> np.ndarray:
        """(4,) bool: axis of the can tilted by more than 45 deg."""
        quat = np.array([self.data.qpos[a + 3:a + 7] for a in self.can_adr])
        return np.abs(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)) < LYING_COS

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ---------------------------------------------------------------- Zustand
    def set_robot_pose(self, x: float, y: float, yaw: float) -> None:
        """Nur fuer Tests/Kalibrierbilder: Rumpf direkt umsetzen."""
        self.data.qpos[[self.j["rx"], self.j["ry"], self.j["ryaw"]]] = x, y, yaw
        self.data.qvel[:] = 0
        self.data.ctrl[:3] = x, y, yaw
        mujoco.mj_forward(self.model, self.data)

    def robot_pose(self) -> np.ndarray:
        q = self.data.qpos
        return np.array([q[self.j["rx"]], q[self.j["ry"]], q[self.j["ryaw"]]], dtype=np.float64)

    def cans_xyz(self) -> np.ndarray:
        return np.array([self.data.qpos[a:a + 3] for a in self.can_adr])

    def cans_off_table(self) -> np.ndarray:
        c = self.cans_xyz()
        return (c[:, 2] < -0.05) | (np.abs(c[:, 0]) > TABLE_X + 0.05) | (np.abs(c[:, 1]) > TABLE_Y + 0.05)

    def to_robot(self, xy: np.ndarray) -> np.ndarray:
        x, y, yaw = self.robot_pose()
        d = np.asarray(xy, float) - np.array([x, y])
        c, s = math.cos(yaw), math.sin(yaw)
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)

    def can_in_pusher(self) -> np.ndarray:
        r = self.to_robot(self.cans_xyz()[:, :2])
        g = self.cfg.geometry
        return (r[:, 0] > g.pusher_x[0]) & (r[:, 0] < g.pusher_x[1] + CAN_R) & (np.abs(r[:, 1]) < g.pusher_half_w[1])

    def in_goal(self) -> np.ndarray:
        """(4, 2) bool: Dosenmitte in der Torzone vor Tor A / Tor B (vorlaeufige Erfolgsdefinition)."""
        c = self.cans_xyz()
        out = np.zeros((4, 2), bool)
        for k, sx in ((0, -1), (1, 1)):
            out[:, k] = (sx * c[:, 0] > TABLE_X - CAN_R - self.cfg.goal_depth) & (np.abs(c[:, 1]) < GOAL_W / 2) & (c[:, 2] > 0.03)
        return out

    def _sample_pan_actual(self, jitter: bool = True) -> float:
        """sim_s1_v7: tatsaechlicher Kopfwinkel aus kommandiertem self.pan (~0,64x Befehl + Offset + Streuung)."""
        if self.cfg.spec != "sim_s1_v7":
            return float(self.pan)
        jit = float(self.v7_rng.normal(0.0, V7_PAN_STEP_SD_DEG)) if jitter else 0.0
        return float(np.clip(self._pan_gain * self.pan + self._pan_offset + jit, -PAN_LIM, PAN_LIM))

    def gt(self) -> dict:
        x, y, yaw = self.robot_pose()
        pan_gt = self.pan_actual if self.cfg.spec == "sim_s1_v7" else self.pan
        return {"gt_robot_xy_yaw": np.array([x, y, yaw], np.float32),
                "gt_cans_xy": self.cans_xyz()[:, :2].astype(np.float32),
                "gt_goals_xy": GOALS_XY,
                "gt_head_pan_tilt_deg": np.array([pan_gt, self.tilt], np.float32),
                "gt_can_in_pusher": self.can_in_pusher(),
                "gt_can_lying": self.cans_lying()}

    # ---------------------------------------------------------------- Bild
    def render_rgb(self) -> np.ndarray:
        pan_eff = self.pan_actual if self.cfg.spec == "sim_s1_v7" else self.pan
        self.model.cam_quat[self.cam] = head_quat(
            pan_eff, self.tilt + self.pitch + self._cam_pitch_step, self._cam_roll_step
        )
        g = self.cfg.geometry
        if g.cam_pivot_x is not None:                # v6/v7: Linse kreist beim Schwenken um die Achse
            r, a = g.cam_pos[0] - g.cam_pivot_x, math.radians(pan_eff)
            self.model.cam_pos[self.cam][:2] = g.cam_pivot_x + r * math.cos(a), r * math.sin(a)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        img = self.renderer.render()
        R = self.cfg.rand
        if R.camera_look:
            return self._camera(img)
        if R.pixel_noise > 0:
            img = np.clip(img + self.rng.normal(0, R.pixel_noise, img.shape), 0, 255).astype(np.uint8)
        return img

    def _camera(self, img):
        """Echte Kamera nachgebildet (camera_look): nach Fortbewegung oft starke Bewegungsunschaerfe und Doppelbild
        (Live-Laeufe 17-31), dazu Defokus, Belichtung, Gamma, Farbstich, Kontrast, Vignette, Rauschen, JPEG."""
        from PIL import Image, ImageFilter
        c, L = self.cam_rng, self.cam_look
        f = img.astype(np.float32)
        moving = self._last_a in MOTION and self._last_a != 0
        if c.random() < (0.75 if moving else 0.15):          # Bewegungsunschaerfe entlang einer Zufallsrichtung
            n = c.uniform(4, 32) if moving else c.uniform(2, 8)
            ang = c.uniform(0, math.pi) if c.random() < 0.4 else c.normal(0, 0.3)
            k = int(min(12, max(2, n)))
            acc = np.zeros_like(f)
            for t in np.linspace(-n / 2, n / 2, k):
                acc += np.roll(f, (int(round(t * math.sin(ang))), int(round(t * math.cos(ang)))), (0, 1))
            f = acc / k
        if moving and c.random() < 0.25:                     # Doppelbild (Wackeln waehrend der Belichtung)
            d = int(c.uniform(5, 25))
            a = c.uniform(0.25, 0.5)
            f = (1 - a) * f + a * np.roll(f, (d if c.random() < 0.6 else 0, 0 if c.random() < 0.6 else d), (0, 1))
        img = np.clip(f, 0, 255).astype(np.uint8)
        if L["defocus"] > 0.2:
            img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(L["defocus"])))
        f = img.astype(np.float32) / 255.0
        f = np.clip(f * L["gain"] * L["cast"], 0, 1) ** L["gamma"]
        f = 0.5 + (f - 0.5) * L["contrast"]
        h, w = f.shape[:2]
        yy, xx = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
        f = f * (1 - L["vignette"] * (xx ** 2 + yy ** 2) / 2)[..., None]
        f = f * 255 + c.normal(0, L["noise"], f.shape)
        img = np.clip(f, 0, 255).astype(np.uint8)
        if L["jpeg"] is not None:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=L["jpeg"])
            img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return img

    def _observe(self, prev_action: int) -> dict:
        self._last_a = int(prev_action)
        if not self.cfg.render:
            from .safety_detector import BIT_CAN_IN_PUSHER, BIT_WALL_NEAR
            x, y, yaw = self.robot_pose()
            c, s = math.cos(yaw), math.sin(yaw)
            # Ray distance along body +x axis to table walls (x=+-TABLE_X, y=+-TABLE_Y)
            ts = []
            if abs(c) > 1e-6:
                t = ((TABLE_X if c > 0 else -TABLE_X) - x) / c
                if t >= 0:
                    ts.append(t)
            if abs(s) > 1e-6:
                t = ((TABLE_Y if s > 0 else -TABLE_Y) - y) / s
                if t >= 0:
                    ts.append(t)
            front_d = min(ts) if ts else 1.5
            cip_any = bool(self.can_in_pusher().any())
            bits = 0
            if cip_any:
                bits |= (1 << BIT_CAN_IN_PUSHER)
            # Mirrors safety_v2 wall_near: fires close to a wall when no can occupies the pusher pocket
            if front_d < 0.20 and not cip_any:
                bits |= (1 << BIT_WALL_NEAR)
            return {"fovea_rgb": None, "periph_rgb": None, "head_pan_deg": np.float32(self.pan),
                    "head_tilt_deg": np.float32(self.tilt), "task_id": self.task_id, "safety_bits": bits,
                    "safety_diag": {"front_wall_dist_m": front_d}, "safety_raw": bits, "timestamp_sec": self.time_sec}
        img = self.render_rgb()
        if self.cfg.rand.stale_p > 0 and self.rng.random() < self.cfg.rand.stale_p:
            img = np.zeros_like(img)
        fov, per = extract_retina_v1(img)
        bits, diag = self.tracker.update(fov, per, self.pan, self.tilt, prev_action_id=prev_action, frame_age_sec=0.0)
        return {"fovea_rgb": fov, "periph_rgb": per, "head_pan_deg": np.float32(self.pan),
                "head_tilt_deg": np.float32(self.tilt), "task_id": self.task_id, "safety_bits": bits,
                "safety_diag": diag, "safety_raw": int(diag["raw_safety_bits"]), "timestamp_sec": self.time_sec}

    # ---------------------------------------------------------------- Schritt
    def step(self, action: int, on_substep=None):
        a = int(action)
        if not 0 <= a < NUM_ACTIONS:
            raise ValueError(f"action {a} not in 0..12")
        v7 = self.cfg.spec == "sim_s1_v7"
        v5 = self.cfg.spec in ("sim_s1_v5", "sim_s1_v6", "sim_s1_v7")
        if a in (3, 4, 7, 8) and self.cfg.rand.can_topple_p > 0:
            self._topple(a)
        if self.cfg.rand.can_lying_p > 0 or self.cfg.rand.can_topple_p > 0:
            self._free_wires()
        if a in MOTION:
            dt = DT_LOCO_V5 if (v5 and a != 0) else DT_STEP
            if v7:
                self._move_v7(a, dt=dt, on_substep=on_substep)
                self.pan_actual = self._sample_pan_actual(jitter=(a != 0))
                if a != 0:
                    self._cam_pitch_step = float(self.v7_rng.normal(0.0, V7_CAM_SETTLE_SD_DEG))
                    self._cam_roll_step = float(self.v7_rng.normal(0.0, V7_CAM_SETTLE_SD_DEG))
                else:
                    self._cam_pitch_step *= 0.5
                    self._cam_roll_step *= 0.5
            else:
                self._move(*(MOTION_V5 if v5 else MOTION)[a], dt=dt, on_substep=on_substep)
        else:
            dt = DT_STEP
            if a == ACTION_LOOK_LEFT:
                self.pan = min(PAN_LIM, self.pan + PAN_STEP)
            elif a == ACTION_LOOK_RIGHT:
                self.pan = max(-PAN_LIM, self.pan - PAN_STEP)
            elif a == ACTION_LOOK_DOWN:
                self.tilt = TILT_DOWN
            elif a == ACTION_LOOK_HOME:
                self.pan, self.tilt = HOME_PAN, HOME_TILT
            if v7:
                self.pan_actual = self._sample_pan_actual(jitter=True)
                self._move_v7(0, dt=dt, on_substep=on_substep)
            else:
                self._move(0.0, 0.0, 0.0, on_substep=on_substep)
        self.t += 1
        self.time_sec += dt
        obs = self._observe(a)
        done, reason = self._termination()
        return obs, done, reason

    def _move(self, fwd, left, yaw_deg, dt=DT_STEP, on_substep=None):
        m, d, R = self.model, self.data, self.cfg.rand
        x, y, yaw = self.robot_pose()
        k = self.slip * (1 + self.rng.normal(0, R.step_noise)) if (fwd or left or yaw_deg) else 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        goal = np.array([x + k * (c * fwd - s * left), y + k * (s * fwd + c * left), yaw + k * math.radians(yaw_deg)])
        start = np.array([x, y, yaw])
        n = int(round(dt / m.opt.timestep))
        ramp = int(n * 0.75)
        for i in range(n):
            d.ctrl[:3] = start + (goal - start) * min(1.0, (i + 1) / ramp)
            mujoco.mj_step(m, d)
            if on_substep is not None and ((i + 1) % 25 == 0 or i + 1 == n):
                on_substep(i + 1, n)

    def _move_v7(self, a: int, dt: float = DT_STEP, on_substep=None):
        """sim_s1_v7: reale asymmetrische Schrittweiten + 3-Achsen-Rauschen + alternierendes Tripod-Pendeln."""
        m, d = self.model, self.data
        x, y, yaw = self.robot_pose()
        start = np.array([x, y, yaw])
        n = int(round(dt / m.opt.timestep))
        if a == 0:
            for i in range(n):
                d.ctrl[:3] = start
                mujoco.mj_step(m, d)
                if on_substep is not None and ((i + 1) % 25 == 0 or i + 1 == n):
                    on_substep(i + 1, n)
            return
        v = self.v7_rng
        mu = (self.cfg.motion or {}).get(a, MOTION_V7[a])
        sd = MOTION_V7_STEP_SD[a]
        esd = MOTION_V7_EP_SD[a]
        bias = self._ep_bias.get(a, (0.0, 0.0, 0.0))
        self._wobble_phase = -self._wobble_phase
        ph = self._wobble_phase
        # Zerlegung der Schrittvarianz in Episoden-Drift, alternierendes Endpendeln (dy/dyaw) und weisses Rauschen
        sd_fwd_in = math.sqrt(max(sd[0] ** 2 - esd[0] ** 2, 0.0))
        pend_y = V7_PENDULUM_SHARE * sd[1]
        sd_y_in = math.sqrt(max(sd[1] ** 2 - esd[1] ** 2 - pend_y ** 2, 0.0))
        pend_yaw = V7_PENDULUM_SHARE * sd[2]
        sd_yaw_in = math.sqrt(max(sd[2] ** 2 - esd[2] ** 2 - pend_yaw ** 2, 0.0))
        fwd = mu[0] + bias[0] + float(v.normal(0.0, sd_fwd_in))
        left = mu[1] + bias[1] + ph * pend_y + float(v.normal(0.0, sd_y_in))
        yaw_deg = mu[2] + bias[2] + ph * pend_yaw + float(v.normal(0.0, sd_yaw_in))
        if self.cfg.rand.contact_slip:
            free = fwd
            fwd, left, yaw_deg = self._apply_contact_slip(a, x, y, yaw, fwd, left, yaw_deg)
        else:
            free = fwd
        if self.cfg.rand.rail_live:
            fwd = self._rail_live(a, x, y, yaw, fwd, free)
        c, s = math.cos(yaw), math.sin(yaw)
        goal = np.array([x + c * fwd - s * left, y + s * fwd + c * left, yaw + math.radians(yaw_deg)])
        ramp = int(n * 0.75)
        sway_yaw = math.radians(V7_MIDSTEP_SWAY_DEG)
        prev_roll = self._cam_roll_step
        for i in range(n):
            u = min(1.0, (i + 1) / ramp)
            sway = ph * math.sin(2.0 * math.pi * u) if u < 1.0 else 0.0
            base = start + (goal - start) * u
            # Seitliches und Gier-Pendeln waehrend des 1-s-Tripod-Gangzyklus im Koerperrahmen
            th_u = base[2]
            cu, su = math.cos(th_u), math.sin(th_u)
            lat = sway * V7_MIDSTEP_SWAY_M
            d.ctrl[0] = base[0] - su * lat
            d.ctrl[1] = base[1] + cu * lat
            d.ctrl[2] = base[2] + sway * sway_yaw
            mujoco.mj_step(m, d)
            if on_substep is not None and ((i + 1) % 25 == 0 or i + 1 == n):
                self._cam_roll_step = prev_roll + 1.4 * sway
                on_substep(i + 1, n)
        self._cam_roll_step = prev_roll

    def _rail_live(self, a: int, x: float, y: float, yaw: float, fwd: float, free: float) -> float:
        """Way forward with a rail ahead as measured live; free: the way without any slip. Elsewhere fwd stays."""
        ahead = [(TABLE_X - abs(x), math.cos(yaw) * math.copysign(1.0, x)), (TABLE_Y - abs(y), math.sin(yaw) * math.copysign(1.0, y))]
        near = [(gap, i, face) for i, (gap, face) in enumerate(ahead) if face > 0.5 and gap < RAIL_NEAR_M]
        if not near:
            return fwd
        gap, i, face = min(near)
        if a in (3, 4, 7, 8):
            return fwd - (RAIL_TURN_BACK_M if gap < 0.26 else 0.0)
        if a not in (1, 5, 6):
            return fwd
        if self.v7_rng.random() < float(np.interp(gap, RAIL_GAP, RAIL_STAND[int(face >= RAIL_STEEP)][i])):
            return free * float(self.v7_rng.uniform(-0.05, 0.15))
        return free * float(self.v7_rng.uniform(0.5, 1.0))

    def _apply_contact_slip(
        self, a: int, x: float, y: float, yaw: float, fwd: float, left: float, yaw_deg: float
    ) -> tuple[float, float, float]:
        """Realer Schiebe- & Banden-Schlupf (kalibriert auf NetResearch 884c3c1 hexa_push_motion.json aus
        vf1+vg1+vg2+vg3+vc1): simuliert das Durchrutschen der 6 Plastikbeine bei getragener Dose (ARC_L 51 %,
        ARC_R 25 % Stall) und beim Anpressen an die Bande (FORWARD 50-64 %, ARC 64-98 % Stall + Wegdrehen)."""
        v = self.v7_rng
        cip = self.can_in_pusher()
        carrying = bool(cip.any())
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = x + 0.175 * c, y + 0.175 * s
        near_y = (y > 0.24 and (s > 0.10 or ty > 0.35)) or (y < -0.24 and (s < -0.10 or ty < -0.35))
        near_x = (x > 0.56 and (c > 0.10 or tx > 0.68)) or (x < -0.56 and (c < -0.10 or tx < -0.68))
        can_at_rail = False
        if carrying:
            cans_xy = self.cans_xyz()[cip, :2]
            can_at_rail = bool(
                np.any(np.abs(cans_xy[:, 1]) > TABLE_Y - CAN_R - 0.03)
                or np.any(np.abs(cans_xy[:, 0]) > TABLE_X - CAN_R - 0.03)
            )
        rail_press = near_y or near_x or can_at_rail
        body_near_rail = abs(y) > 0.25 or abs(x) > 0.58

        if a == 1:  # FORWARD
            if rail_press:
                if v.random() < 0.58:
                    fwd *= float(v.uniform(0.0, 0.28))
                    yaw_deg += float(v.normal(0.0, 3.8))
                else:
                    fwd *= float(v.uniform(0.45, 0.90))
                    yaw_deg += float(v.normal(0.0, 2.0))
            elif carrying:
                if v.random() < 0.08:
                    fwd *= float(v.uniform(0.15, 0.35))
                else:
                    fwd *= 0.92
        elif a == 5:  # ARC_LEFT
            if rail_press:
                if v.random() < 0.78:
                    fwd *= float(v.uniform(0.0, 0.25))
                    yaw_deg = float(v.normal(0.3, 2.2))
                else:
                    fwd *= float(v.uniform(0.30, 0.65))
                    yaw_deg *= float(v.uniform(0.25, 0.60))
            elif carrying:
                if v.random() < 0.51:
                    fwd *= float(v.uniform(0.0, 0.35))
                    yaw_deg = yaw_deg * float(v.uniform(0.10, 0.55)) + float(v.normal(0.0, 1.5))
                else:
                    fwd *= float(v.uniform(0.55, 0.95))
                    yaw_deg *= float(v.uniform(0.55, 0.95))
        elif a == 6:  # ARC_RIGHT
            if rail_press:
                if v.random() < 0.74:
                    fwd *= float(v.uniform(0.0, 0.25))
                    yaw_deg = float(v.normal(-1.0, 2.6))
                else:
                    fwd *= float(v.uniform(0.30, 0.65))
                    yaw_deg *= float(v.uniform(0.25, 0.60))
            elif carrying:
                if v.random() < 0.25:
                    fwd *= float(v.uniform(0.10, 0.40))
                    yaw_deg *= float(v.uniform(0.35, 0.70))
                else:
                    fwd *= float(v.uniform(0.75, 0.95))
                    yaw_deg *= float(v.uniform(0.75, 0.95))
        elif a == 2:  # BACKWARD
            if body_near_rail:
                if v.random() < 0.20:
                    fwd *= float(v.uniform(0.15, 0.45))
                    yaw_deg += float(v.normal(0.0, 2.5))
            elif carrying and v.random() < 0.15:
                fwd *= float(v.uniform(0.25, 0.55))
        elif a in (3, 4, 7, 8):  # TURN / STRAFE
            if body_near_rail:
                yaw_deg *= float(v.uniform(0.68, 0.92))
            elif carrying:
                yaw_deg *= float(v.uniform(0.82, 0.98))
        return fwd, left, yaw_deg

    def _termination(self):
        ig = self.in_goal()
        tc, tg = self.target_can, self.target_goal
        if ig[tc, tg]:
            return True, "success"
        if ig.any():
            return True, "wrong_can_in_goal"
        if self.cans_off_table().any():
            return True, "can_off_table"
        if self.t >= self.cfg.max_steps:
            return True, "timeout"
        return False, ""
