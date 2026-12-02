# `sim/` — Neutrale Simulation & Retina

Dieser Ordner enthält ausschließlich die gemeinsam genutzte neutrale MuJoCo-Simulation und die identische `retina_v1`-Abtastung (`48×48`-Fovea + `16×16`-Peripherie gemäß [`spec/SPEC.md`](../spec/SPEC.md)).

- Vom Nutzer ausdrücklich zur gemeinsamen Ausführung durch `NetResearch` und `ProveNet` freigegeben.
- Keine Forschungs-/Trainingslogik der beiden Kern-Repos hier ablegen.

| Datei | Owner | Inhalt |
| :--- | :--- | :--- |
| `retina.py` | ProveNet | `extract_retina_v1` (Referenz für sim und robot) |
| `safety_detector.py` | ProveNet | `compute_safety_bits_v1`, `apply_safety_shield_v1` |
| `hexapush_sim.py` | NetResearch | S1-MuJoCo-Szene `HexaPushSim` (`sim_s1_v0`) |
| `policies.py` | NetResearch | Datenstrategien `Babble` (eigene Erfahrung) und `GtExpert` (Prüfstein, sieht nur `gt_*`) |
| `generate.py` | NetResearch | Headless-Batch-Generator (NPZ nach SPEC 5, `source = sim_mujoco`) |

## S1-Szene (`sim_s1_v0`)

- Tisch `1.50 × 0.80 m`, Banden `0.07 m`, 4 Dosen (`Ø 0.075 m`, `0.11 m`, freie Körper), Tor A (2×3-Schachbrett, `x = −0.75`), Tor B (Zielscheibe, `x = +0.75`), `0..5` neutrale Störobjekte, Raum mit zufälligen Wänden und Möbeln hinter dem Tisch.
- Roboter: Rumpf über Gleit-/Giergelenke mit Positionsreglern geführt, damit Banden und Dosen ihn aufhalten. Die Beine sind nur sichtbar. Der Schieber besteht aus zwei Draht-Kapseln (Trichter `0.082 → 0.106 m`, `0.07 m` tief, `0.032 m` hoch).
- Je Aktion `dt_step = 0.20 s`, Schrittweiten nach SPEC 3 × Schlupf je Episode (`0.8–1.1`) × Rauschen je Schritt (`±10 %`). Mit dem Schlupffaktor 1 gemessen: `FORWARD 0.038 m`, `TURN 11.7°`, `ARC 0.033 m + 7.8°`, `STRAFE 0.024 m`.
- Kopf: Kamera am Rumpf, Pan/Tilt nach SPEC 3. Start in `LOOK_HOME` `(0°, −10°)`.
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

## Offene Kalibrierung (geschätzt aus den S0-Live-Frames, bitte mit Messwerten ersetzen)

`Geometry` in `hexapush_sim.py`:
- Kamerahöhe `0.14 m` und Lage `0.075 m` vor der Rumpfmitte.
- `fovy 41°` (RPi-Kamera v1).
- Rumpf `0.20 × 0.22 m` inklusive Beinen.
- Schieberlage.

Außerdem offen: Torform (Tafel an der Bande oder Öffnung?) und damit die Torzone.

Befund mit dieser vorläufigen Geometrie (6 Szenen, je Dose geradeaus vor dem Roboter):
- `can_in_pusher` springt bei Dosen **25–50 cm vor** dem Roboter fast immer an, bei einer Dose **im** Schieber nur zu 33–38 %.
- `wall_near` springt an den `0.07 m`-Banden nie an (Abstand 2–20 cm), weil die Kamera über die Bande hinwegsieht.

Beides hängt an Kamerahöhe und -neigung. Es ist deshalb erst mit gemessener Geometrie aussagekräftig.
