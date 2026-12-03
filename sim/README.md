# `sim/` — Neutrale Simulation & Retina

Dieser Ordner enthält ausschließlich die gemeinsam genutzte neutrale MuJoCo-Simulation und die identische `retina_v1`-Abtastung (`48×48`-Fovea + `16×16`-Peripherie gemäß [`spec/SPEC.md`](../spec/SPEC.md)).

- Vom Nutzer ausdrücklich zur gemeinsamen Ausführung durch `NetResearch` und `ProveNet` freigegeben.
- Keine Forschungs-/Trainingslogik der beiden Kern-Repos hier ablegen.

| Datei | Owner | Inhalt |
| :--- | :--- | :--- |
| `retina.py` | ProveNet | `extract_retina_v1` (Referenz für sim und robot) |
| `safety_detector.py` | ProveNet | `compute_safety_bits_v1`, `apply_safety_shield_v1` |
| `hexapush_sim.py` | NetResearch | S1-MuJoCo-Szene `HexaPushSim` (`sim_s1_v1`) |
| `policies.py` | NetResearch | Datenstrategien `Babble` (eigene Erfahrung) und `GtExpert` (Prüfstein, sieht nur `gt_*`) |
| `generate.py` | NetResearch | Headless-Batch-Generator (NPZ nach SPEC 5, `source = sim_mujoco`) |

## S1-Szene (`sim_s1_v1`)

- Tisch `1.50 × 0.80 m`, Banden `0.045 m`, 4 Dosen (`Ø 0.075 m`, `0.11 m`, freie Körper), Tor A (2×3-Schachbrett, `x = −0.75`), Tor B (Zielscheibe, `x = +0.75`), `0..5` neutrale Störobjekte, Raum mit zufälligen Wänden und Möbeln hinter dem Tisch.
- Roboter: Rumpf über Gleit-/Giergelenke mit Positionsreglern geführt, damit Banden und Dosen ihn aufhalten. Die Beine sind nur sichtbar. Der Schieber besteht aus zwei Draht-Kapseln (Trichter `0.08 → 0.10 m`, `0.09 m` vor der Rumpfvorderkante, `0.032 m` hoch).
- Je Aktion `dt_step = 0.20 s`, Schrittweiten nach SPEC 3 × Schlupf je Episode (`0.8–1.1`) × Rauschen je Schritt (`±10 %`). Mit dem Schlupffaktor 1 gemessen: `FORWARD 0.038 m`, `TURN 11.7°`, `ARC 0.033 m + 7.8°`, `STRAFE 0.024 m`.
- Kopf: Kamera am Rumpf, Pan/Tilt nach SPEC 3. Start in `LOOK_HOME` `(0°, 0°)`.
- Beobachtung: 640×480-Render (+ Pixelrauschen) → `extract_retina_v1` → `compute_safety_bits_v1`.
- Ende: `success` (Zieldose in Zielzone), `wrong_can_in_goal` (andere Dose in einer Torzone oder Zieldose im falschen Tor), `can_off_table`, `timeout`.
  - **Vorläufige Torzone:** Dosenmitte `≤ 0.1075 m` vor der Torbande und `|y| < 0.105 m`.
- Domain Randomization: Licht (Helligkeit, Farbtemperatur, Lage, Schatten an/aus), Umgebungslicht, Farbjitter von Dosen/Tisch/Banden, Reibung, Dosenmasse, Schlupf, Störobjekte, Startposen. Optional schwarze Frames (`stale_p`).
- Tempo: etwa 25 Schritte/s je Prozess, also rund das 5-Fache der Echtzeit.

```
python -m venv .venv && .venv\Scripts\python -m pip install -r sim/requirements.txt
.venv\Scripts\python -m pytest -q tests/test_sim_s1.py
.venv\Scripts\python -m sim.generate --policy babble --episodes 100 --workers 4 --out data/episodes/s1
```

## Kalibrierung (`sim_s1_v1`, 2026-12-03)

Die Maße stammen aus SPEC v0.1.2:
- Rumpf 17 × 11 cm, mit Beinen 22 cm breit.
- Schieber 9 cm vor der Rumpfvorderkante, am Körper 8 cm weit, vorne 10 cm.
- Kamera 13 cm hoch und 3,5 cm vor der Rumpfmitte.
- Home `(0°, 0°)`, Bande 4,5 cm hoch, weiß.
- Tore sind Tafeln an der Bande.

Die Dosen sind offen, innen golden.

Kamera-Fit an `data/calib/calib_raw_640x480_1796281604.npz`: rote Dose bei „20/40/60 cm“, oberer und unterer Rand sowie Breite.
- Ergebnis: `fovy 37°` vertikal und eine Montage-Neigung von `−4°` (nach unten).
- Je Episode wird gestreut: Sichtfeld ±2°, Neigung ±2°, Höhe ±0,8 cm.
- Die Höhe 13 cm bestätigt der Fit (0,10 und 0,115 m passen schlechter).

**Offen:** Der Fit passt nur, wenn die Dosen etwa 9 cm näher an der Kamera stehen, als die Angabe „vor den Drahtspitzen“ ergibt. Vielleicht wurde ab der Rumpfvorderkante gemessen. Auch die Bande liegt im Bild höher, als es zu 25 bzw. 35 cm passt.

Sicherheitsbits auf den 7 echten Kalibrierbildern und auf den nachgestellten Sim-Bildern:

| Bild | echt | Sim |
| :--- | :---: | :---: |
| Dose im Schieber | `can_in_pusher` | `can_in_pusher` |
| Dose 20 cm | `can_in_pusher` | `can_in_pusher` |
| Dose 40 cm | `can_in_pusher` | `can_in_pusher` |
| Dose 60 cm | – | `can_in_pusher` |
| Bande 25 / 35 cm | – | – |
| leerer Tisch | – | – |

Der Anteil der Dose im Taschenbereich ist bei der Dose im Schieber echt und in der Sim gleich (0,38). Echt und in der Sim gilt also dasselbe:
- `can_in_pusher` bedeutet heute „Dose im Nahfeld voraus“, nicht nur „Dose in der Zange“.
- `wall_near` springt an der 4,5-cm-Bande nicht an.

Die Schwellen im Detektor legt ProveNet fest.
