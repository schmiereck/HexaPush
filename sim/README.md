# `sim/` — Neutrale Simulation & Retina

Dieser Ordner enthält ausschließlich die gemeinsam genutzte neutrale MuJoCo-Simulation und die identische `retina_v1`-Abtastung (`48×48`-Fovea + `16×16`-Peripherie gemäß [`spec/SPEC.md`](../spec/SPEC.md)).

- Vom Nutzer ausdrücklich zur gemeinsamen Ausführung durch `NetResearch` und `ProveNet` freigegeben.
- Keine Forschungs-/Trainingslogik der beiden Kern-Repos hier ablegen.

| Datei | Owner | Inhalt |
| :--- | :--- | :--- |
| `retina.py` | ProveNet | `extract_retina_v1` (Referenz für sim und robot) |
| `safety_detector.py` | ProveNet | `compute_safety_bits_v1`, `apply_safety_shield_v1` |
| `hexapush_sim.py` | NetResearch | S1-MuJoCo-Szene `HexaPushSim` (`sim_s1_v5`, alt `sim_s1_v4` über `SimConfig(spec=...)`) |
| `policies.py` | NetResearch | Datenstrategien `Babble` (eigene Erfahrung) und `GtExpert` (Prüfstein, sieht nur `gt_*`) |
| `generate.py` | NetResearch | Headless-Batch-Generator (NPZ nach SPEC 5, `source = sim_mujoco`) |
| `safety_sweep.py` | NetResearch | Treffer-/Fehlalarmraten der Sicherheitsbits gegen die Wahrheit |

## S1-Szene (`sim_s1_v5 / v4`)

- **`sim_s1_v5` (Standard seit 2026-12-04):** Eine Fortbewegungsaktion ist ein Gangzyklus von 1 s. Die Schrittweiten
  hat ProveNet mit dem Nutzer am echten RaspClaws gemessen (`robot/measure_gait.py`, je Aktion 3 s, je ein Lauf, rechts
  spiegelsymmetrisch): FORWARD 3,2 cm, BACKWARD 3,0 cm, TURN 13°, ARC 2 cm + 10°, jeweils × Schlupf × Rauschen.
  **STRAFE_LEFT/RIGHT drehen** wie TURN, denn die Hardware hat keinen Seitwärtsgang (Adeept `protocol.py`). Kopf und
  STOP 0,2 s. `timestamp_sec` zählt die echte Zeit. Generator: `--spec sim_s1_v4` für das alte Verhalten.
- Für `sim_s1_v4` gilt der Rest dieses Abschnitts:

- Tisch `1.50 × 0.80 m`, Banden `0.045 m`, 4 Dosen (`Ø 0.075 m`, `0.11 m`, freie Körper), Tor A (2×3-Schachbrett, `x = −0.75`), Tor B (Zielscheibe, `x = +0.75`), `0..5` neutrale Störobjekte, Raum mit zufälligen Wänden und Möbeln hinter dem Tisch.
- Roboter: Rumpf über Gleit-/Giergelenke mit Positionsreglern geführt, damit Banden und Dosen ihn aufhalten. Die Beine sind nur sichtbar. Der Schieber besteht aus zwei Draht-Kapseln (Trichter `0.08 → 0.10 m`, `0.09 m` vor der Rumpfvorderkante, `0.032 m` hoch).
- Je Aktion `dt_step = 0.20 s`, Schrittweiten nach SPEC 3 × Schlupf je Episode (`0.8–1.1`) × Rauschen je Schritt (`±10 %`). Mit dem Schlupffaktor 1 gemessen: `FORWARD 0.038 m`, `TURN 11.7°`, `ARC 0.033 m + 7.8°`, `STRAFE 0.024 m`.
- Kopf: Kamera am Rumpf. Start in `LOOK_HOME` `(0°, 0°)`. Seit `sim_s1_v4` wie am echten RaspClaws (ProveNet 2a5ec31):
  `LOOK_LEFT/RIGHT` ±15° je Aktion bis ±60°, `LOOK_DOWN` geht sofort auf −9,93° und bleibt dort. SPEC 3 nennt noch
  ±10° und −45°.
- Beobachtung: 640×480-Render (+ Pixelrauschen) → `extract_retina_v1` → `SafetyTrackerV2` (safety_v2, SPEC v0.1.4). `safety_raw` sind die Rohbits ohne Latch.
- Generator: Der Schild `apply_safety_shield_v1` wirkt wie auf dem Roboter. `action_id` ist die ausgeführte Aktion, `proposed_action` die der Strategie (`--no-shield` schaltet ihn ab).
- Ende: `success` (Zieldose in Zielzone), `wrong_can_in_goal` (andere Dose in einer Torzone oder Zieldose im falschen Tor), `can_off_table`, `timeout`.
  - **Vorläufige Torzone:** Dosenmitte `≤ 0.1075 m` vor der Torbande und `|y| < 0.105 m`.
- Domain Randomization: Licht (Helligkeit, Farbtemperatur, Lage, Schatten an/aus), Umgebungslicht, Farbjitter von Dosen/Tisch/Banden, Reibung, Dosenmasse, Schlupf, Störobjekte, Startposen. Optional schwarze Frames (`stale_p`).
- Tempo: etwa 25 Schritte/s je Prozess, also rund das 5-Fache der Echtzeit.

```
python -m venv .venv && .venv\Scripts\python -m pip install -r sim/requirements.txt
.venv\Scripts\python -m pytest -q tests/test_sim_s1.py
.venv\Scripts\python -m sim.generate --policy babble --episodes 100 --workers 4 --out data/episodes/s1
```

## Kalibrierung (`sim_s1_v2`, 2026-12-03)

Die Maße stammen aus SPEC v0.1.3:
- Rumpf 17 × 11 cm, mit Beinen 22 cm breit.
- Schieber 9 cm vor der Rumpfvorderkante, am Körper 8 cm weit, vorne 10 cm.
- Kamera 13 cm hoch und 3,5 cm vor der Rumpfmitte.
- Home `(0°, 0°)`, Bande 4,5 cm hoch, weiß.
- Tore sind Tafeln an der Bande.
- Die Dosen haben farbige Deckel; `open_can_p > 0` mischt offene, innen goldene Dosen bei.

Kamera-Fit an `data/calib/calib_raw_640x480_1796281604.npz`:
- Gemessen wird die rote Dose in 20/40/60 cm Abstand, von der Rumpfvorderkante bis zur Dosenmitte (vom Nutzer bestätigt).
- Ergebnis: `fovy 41°` vertikal (wie die RPi-Kamera v1) und eine Montage-Neigung von `−4.5°`.
- Je Episode wird gestreut: Sichtfeld ±2°, Neigung ±2°, Höhe ±0,8 cm.

Behobene Fehler:
- `sim_s1_v1`: Die nahe Clipping-Ebene lag bei 11 cm, deshalb waren Dosen im Schieber und die Drähte unsichtbar. Sie liegt jetzt bei 5 mm.
- Licht: Ein Teil kommt jetzt aus Kamerarichtung, ein Füll-Licht schräg, damit senkrechte Flächen wie die Bande hell werden.

## Sicherheitsbits: Sim-Sweep (`python -m sim.safety_sweep`)

Der Sweep prüft `safety_v1` (Stand 73cd205) gegen die Wahrheit. Er läuft über 30 Szenen mit voller Randomisierung, der Kopf steht auf Home. Abstände gelten ab der Rumpfvorderkante, bei der Dose bis zur Dosenmitte.

**Dose:**

| Dose (Mitte) | gt | n | `can_in_pusher` |
| :--- | :---: | ---: | ---: |
| 3–9 cm (im Schieber) | 1 | 240 | 0,78–0,88 |
| 12 cm (Spitze) | 1 | 60 | 0,73 |
| 15 cm | 0 | 60 | 0,17 |
| 20–60 cm | 0 | 300 | 0,00 |

**Bande:**

| Bande | n | `wall_near` | `can_in_pusher` (falsch) |
| :--- | ---: | ---: | ---: |
| 2–5 cm | 120 | 0,00 | 0,37 |
| 10 cm | 60 | 0,00 | 0,25 |
| 15 cm | 60 | 0,02 | 0,05 |
| 20–30 cm | 180 | 0,12–0,25 | 0,00 |
| 35–60 cm | 180 | 0,00 | 0,00 |

Freier Tisch: n = 180, beide Bits 0,00.

Befunde:
- **Nahe Bande:** Bei 2–10 cm Abstand ist die Bande ganz unter dem Bildrand, die Kamera blickt über die Bande in den Raum. `wall_near` springt dann nie an; erkannt wird die Bande nur bei 20–30 cm und dort selten (12–25 %), weil die Helligkeitsschwelle (≥ 190) vom Licht abhängt.
- **Bunter Raum:** Bunte Gegenstände im Raum hinter der Bande lösen `can_in_pusher` falsch aus. In der Sim haben die Raumobjekte zufällige, teils gesättigte Farben; der echte Raum ist vermutlich weniger bunt.

Die Rohdaten schreibt der Sweep als CSV nach `data/sweeps/`.
