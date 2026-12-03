# HexaPush — Gemeinsame Spezifikation (`SPEC v0.1.4`)

Version: `0.1.4` (`safety_v2` mit relativem Bandenkontrast, Dosenfarben-Hue-Filter, `SafetyTrackerV2`-Banden-Hysterese und expliziter dynamischer Kopfneigung als Projektziel).
Änderungen an Schnittstellen oder Codes erhöhen die Versionsnummer und werden über ACC abgestimmt.

---

## 1. Arena & Physische Spielmaße (gemessen am echten Hardware-Aufbau)

- **Tisch & Banden:** ca. `1.50 m × 0.80 m` (`X ∈ [-0.75, +0.75] m`, `Y ∈ [-0.40, +0.40] m`), glatte Oberfläche mit umlaufender Bande, **Bandenhöhe `0.045 m` (`4,5 cm`)**.
- **Dosen (4 Zielobjekte):** Zylinder, Höhe `0.11 m` (`11 cm`), Durchmesser `0.075 m` (`7,5 cm`), stehend auf dem Tisch **mit farbigem Deckel in jeweiliger Dosenfarbe** (1:1 deckungsgleich zu einfarbigen Zylindern in MuJoCo, auch im Nahbereich im Schieber):
  - `can_id = 0`: **rot** (`red`)
  - `can_id = 1`: **grün** (`green`)
  - `can_id = 2`: **blau** (`blue`)
  - `can_id = 3`: **gelb** (`yellow`)
- **Störobjekte:** Beliebige Haushalts-/Laborobjekte auf dem Tisch, die in Farbe/Form von Ziel-Dosen und Toren getrennt werden müssen (Verdeckung und Umfahren explizit möglich).
- **Tore (2 Stück, gegenüberliegende schmale `0.80 m`-Tischseiten):** ca. DIN A5 quer (`0.21 m × 0.15 m`) **direkt als Tafel an der Bande, ohne Öffnung/Ausschnitt in der Bande**:
  - `goal_id = 0` (**Tor A**, `X = -0.75 m`): Hochkontrastiges **`2×3`-Schwarz-Weiß-Schachbrett** (Feldgröße ca. `7 × 7,5 cm`; optional schmaler Cyan-Rahmen).
  - `goal_id = 1` (**Tor B**, `X = +0.75 m`): Hochkontrastige **konzentrische Schwarz-Weiß-Zielscheibe** oder **fettes schwarzes „X“** auf weißem Grund (optional schmaler Magenta-Rahmen).
  - *Begründung:* Grundfarben Rot/Grün/Blau/Gelb sind für die Dosen reserviert; grobe S/W-Geometrie bleibt in `48×48`/`16×16` auch über `1.50 m`, bei schwankendem Licht und bei Teilverdeckung durch eine Dose eindeutig.
- **Roboter & Schieber (Adeept RaspClaws, gemessen):**
  - Rumpf: Länge `0.17 m` (`17 cm`), Breite ohne Beine `0.11 m` (`11 cm`), Gesamtbreite mit Beinen `0.22 m` (`22 cm`).
  - Zwei vordere Federdrähte: ragen **`0.09 m` (`9 cm`)** über die Rumpfvorderkante hinaus (Spitzen bei `+0.175 m` vor Rumpfmitte), Abstand am Körper **`0.08 m` (`8 cm`)**, Öffnungsweite vorne **`0.10 m` (`10 cm`)**, Höhe `0.025–0.04 m` über Tisch.
  - Kamera (Raspberry Pi Kamera über `picamera2`, Standard-Weitwinkel): Höhe **`0.13 m` (`13 cm`)** über Tisch, Position **`0.05 m` (`5 cm`)** hinter Rumpfvorderkante (`+0.035 m` vor Rumpfmitte), **Home-Position waagerecht (`tilt = 0.0°`, `pan = 0.0°`)**.
  - Ermöglicht „in die Zange nehmen“ und Drehen, um Dosen von der Bande und aus den Ecken zu lösen; bei geradeaus blickendem Kopf bleibt der obere Dosenrand einer gegriffenen Dose unten mittig sichtbar, ohne das Spielfeld voraus zu verdecken.
- **Aufgabe (`task_id`):** `(target_can_id ∈ {0,1,2,3}, target_goal_id ∈ {0,1})` → `8` Aufgaben (`task_id = target_can_id * 2 + target_goal_id`).

---

## 2. Kamera & Referenz-Retina (`retina_v1`)

Beide Seiten (`sim/` und `robot/`) rufen **exakt dieselbe Referenz-Implementierung** [sim/retina.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/retina.py) (`extract_retina_v1`) auf.

- **Kanalreihenfolge:** Strikt **`RGB`** (`uint8`, niemals `BGR` — Kamera-Frames aus OpenCV müssen vor Übergabe via `bgr_to_rgb()` konvertiert werden).
- **Kanonische Rohbildgröße:** `640 × 480` (`H = 480, W = 640`, `4:3`). Der reale RaspClaws ZMQ-Stream liefert `320 × 240` (`4:3`, gemessen `fovx ≈ 37°–46°`, `fovy ≈ 28°–36°`); `extract_retina_v1` skaliert proportional und erzeugt für beide Seiten identische Ausgabegrößen.
- **Fixpunkt & dynamische Kopfneigung (Projektziel):** Fest auf der **Bildmitte** `(319.5, 239.5)` — die Blickrichtung wird dynamisch über **`head_pan_deg` und `head_tilt_deg`** gesteuert. Insbesondere **`LOOK_DOWN` / `LOOK_HOME`** sind als aktives Betriebswerkzeug vorgesehen, um bei `4,5 cm` niedrigen Banden den Nahbereich (`< 20 cm`) vor den Drahtspitzen zu prüfen.
- **Abtastung & Interpolation (2D-Integralbild-Flächenmittel):**
  - **`fovea_rgb` (`uint8[3, 48, 48]`):**
    - Innerer `32×32`-Kern (`u, v ∈ [-16, +16]` Zellen) mit **`6 × 6 px`** pro Zelle → deckt exakt das zentrale **`192 × 192 px`** Schärfefeld (`x ∈ [224, 416)`, `y ∈ [144, 336)`) verzerrungsfrei ab.
    - Äußerer Ring (`8` Zellen pro Seite bis zum Bildrand `0` bzw. `640`/`480`) mit C1-stetiger quadratischer Dehnung bis exakt zum Bildrand (`x0/x1` bzw. `y0/y1` lückenlos partitioniert).
  - **`periph_rgb` (`uint8[3, 16, 16]`):** Exaktes `16×16`-Flächenmittel über das gesamte `640×480`-Sichtfeld (`40 × 30 px` pro Zelle).

| Feld | Typ & Form | Beschreibung |
| :--- | :--- | :--- |
| `fovea_rgb` | `uint8[3, 48, 48]` | Gewölbte Integralbild-Fovea (`RGB`, fester zentraler `192×192 px`-Kern) |
| `periph_rgb` | `uint8[3, 16, 16]` | Globales `16×16`-Vollbild-Flächenmittel (`RGB`) |
| `head_pan_deg` | `float32` | Aktueller Kopf-Schwenkwinkel in Grad (`-60.0..+60.0`, `0` = geradeaus) |
| `head_tilt_deg` | `float32` | Aktueller Kopf-Neigewinkel in Grad (`-45.0..+30.0`, negativ = nach unten Richtung Schieber) |
| `task_id` | `uint8` | Gewünschter Auftrag `0..7` `(target_can_id, target_goal_id)` |

---

## 3. Diskreter Aktionsraum & Zeitbasis (`actions_v1`)

- **Nominale Regelrate:** **`5.0 Hz`** (`dt_step = 0.20 s` je Regelungsschritt, identisch als Ziel-Schrittzeit in `sim/` und `robot/`).
- **Schrittweiten (einheitlicher Richtwert für Simulation & Hardware-Kalibrierung):**

| `action_id` | Name | RaspClaws TCP-Mapping | Pulsdauer / Schrittweite (`dt = 0.20 s`) | Bedeutung |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `STOP` | `DS` + `TS` | sofort (`0 m`, `0°`) | Anhalten / Stillstand |
| `1` | `FORWARD` | `forward` | `0.20 s` (`~0.04 m` vorwärts) | Geradeaus vorwärts schieben/laufen |
| `2` | `BACKWARD` | `backward` | `0.20 s` (`~0.04 m` rückwärts) | Rückwärts ausparken / vom Rand lösen |
| `3` | `TURN_LEFT` | `left` | `0.20 s` (`~+12°` Gier links) | Auf der Stelle links drehen (auch zum Zange-Ausrichten) |
| `4` | `TURN_RIGHT` | `right` | `0.20 s` (`~-12°` Gier rechts) | Auf der Stelle rechts drehen |
| `5` | `ARC_LEFT` | `forwardLeftArc` | `0.20 s` (`~0.035 m` + `+8°` links) | Vorwärts-Linksbogen (Feinanfahrt / Mitführen) |
| `6` | `ARC_RIGHT` | `forwardRightArc` | `0.20 s` (`~0.035 m` + `-8°` rechts) | Vorwärts-Rechtsbogen |
| `7` | `STRAFE_LEFT` | `strafeLeft` | `0.20 s` (`~0.025 m` links) | Seitwärts links (Ausrichten / Bande lösen) |
| `8` | `STRAFE_RIGHT` | `strafeRight` | `0.20 s` (`~0.025 m` rechts) | Seitwärts rechts |
| `9` | `LOOK_LEFT` | `lookLeft` | `+10.0°` Pan (geklemmt auf `[-60°, +60°]`) | Kopf nach links schwenken |
| `10` | `LOOK_RIGHT` | `lookRight` | `-10.0°` Pan (geklemmt auf `[-60°, +60°]`) | Kopf nach rechts schwenken |
| `11` | `LOOK_DOWN` | `lookDown` | `-10.0°` Tilt (geklemmt auf `[-45°, +30°]`) | Kopf nach unten neigen (Nahbereich im Schieber) |
| `12` | `LOOK_HOME` | `lookHome` | Rückstellung auf `(pan=0°, tilt=0°)` | Kopf in Grundstellung (waagerecht voraus) |

---

## 4. Dual-Port Latent-Schnittstelle & Gemeinsamer Sicherheits-Detektor (`latent_port_v1`, `safety_v1`)

1. **Kontinuierlicher Latent (in `netresearch/`):** Objekt-Slots (`Ziel-Dose`, `Ziel-Tor`, `Störobjekt/Verdeckung`, `Bande/Ecke`), Weltmodell, Wertfunktion, Tag/Nacht-Konsolidierung.
   - **`task_id`-Träger:** `task_id ∈ 0..7` wird **nicht** fest in den 16-Bit-Port kodiert, sondern geht in den NetResearch-Encoder ein und wird implizit von den freien Entscheidungsbits (`Bits 0..11`) mitgetragen.
2. **Diskreter 16-Bit-Port (`uint16` Code `0..65535` → ProveNet Regler / Schild):**

| Bitbereich | Typ | Eigentümer | Belegung |
| :--- | :--- | :--- | :--- |
| `Bits 0..11` | **Freie Entscheidungsbits** (`12 Bit`) | NetResearch (gelernt, wie `K2`) | Durch End-to-End-/Wert-Planung gelernte Repräsentation (inkl. Aufgabenbezug aus `task_id`) |
| `Bit 12` | **Festes Sicherheitsbit (`safety_v2` Bit 0)** | [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) | `wall_near` (`1` = neigungsangepasstes Bandenband `periph[:, r0:r1, 1:15]` neutral-hell mit `>= 70 %` vs. Raumhintergrund `+42`, oder aktiver Latch in `SafetyTrackerV2` im `< 20 cm`-Totwinkel) |
| `Bit 13` | **Festes Sicherheitsbit (`safety_v2` Bit 1)** | [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) | `camera_stale` (`1` = `frame_age_sec > 0.60 s` oder schwarzes/defektes Bild `mean < 2.0`) |
| `Bit 14` | **Festes Sicherheitsbit (`safety_v2` Bit 2)** | [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) | `can_in_pusher` (`1` = Dosenfarbe R/G/B/Y füllt `periph[:, 13:16, 2:14]` zu `>= 55 %` bei `sat >= 50`, `hsv_s >= 0.42`; im `wall_near`-Latch ohne vorherige Dose unterdrückt) |
| `Bit 15` | **Festes Sicherheitsbit (`safety_v2` Bit 3)** | [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) | `servo_or_tilt_limit` (`1` = `|pan| >= 58°` oder `tilt <= -43°` oder `tilt >= 28°`) |

**Identischer Sicherheits-Detektor in `sim/` und `robot/`:** Beide Seiten nutzen `compute_safety_bits_v1(...)` sowie den zustandsbehafteten **`SafetyTrackerV2`** aus [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) (`wall_latch` + Anti-Spoof-Schutz gegen bunte Raumobjekte hinter einer nahen Bande), damit keine Sim-to-Real-Lücke entsteht.

**Formale ProveNet-Sicherheitsinvarianten (über alle `65.536` Codes formal bewiesen):**
- `valid_action_range`: Ausgabeaktion immer in `0..12`.
- `camera_stale_stop`: Wenn `Bit 13 == 1` (`camera_stale`), muss `action == 0` (`STOP`).
- `wall_near_guard`: Wenn `Bit 12 == 1` (`wall_near`) und `Bit 14 == 0` (`can_in_pusher == 0`), sind Vorwärtsbewegungen (`FORWARD=1`, `ARC_LEFT=5`, `ARC_RIGHT=6`) verboten (`→ STOP`).
- `servo_limit_guard`: Wenn `Bit 15 == 1`, dürfen keine weiteren Kopf-Schwenks (`LOOK_LEFT=9`, `LOOK_RIGHT=10`, `LOOK_DOWN=11`) ausgelöst werden (`→ STOP`).

---

## 5. Episoden-Daten, Kausalität & Simulation (`data/episodes/`, `sim/`)

### 5.1 Kausalitätsregel & Zeitbezug
- **`action_id[t]` wird nach Beobachtung des Bildes `t` (`fovea_rgb[t]`, `periph_rgb[t]`) ausgeführt** und führt zum Folgebild `t + 1`.
- Pro Episode werden folgende Felder in `.npz` gespeichert und in `data/episodes/episodes_index.csv` indiziert:

| Feld | Typ & Form | Beschreibung |
| :--- | :--- | :--- |
| `fovea_rgb` | `uint8[T, 3, 48, 48]` | Fovea-Beobachtung zu Schritt `t` |
| `periph_rgb` | `uint8[T, 3, 16, 16]` | Peripherie-Beobachtung zu Schritt `t` |
| `head_pan_deg` | `float32[T]` | Kopf-Pan zu Schritt `t` |
| `head_tilt_deg` | `float32[T]` | Kopf-Tilt zu Schritt `t` |
| `task_id` | `uint8[T]` | Aufgabe `0..7` |
| `action_id` | `uint8[T]` | Ausgeführte Aktion `0..12` nach Beobachtung `t` |
| `safety_bits` | `uint8[T]` | Aus `compute_safety_bits_v1` (`Bits 0..3` = `wall_near, camera_stale, can_in_pusher, servo_limit`) |
| `timestamp_sec` | `float64[T]` | Monotoner Zeitstempel in Sekunden |
| `done` | `bool[T]` | `True` am Endschritt der Episode |
| `success` | `bool` (Skalar) | `True` genau dann, wenn Zieldose im Zieltor liegt |
| `termination_reason` | `str` (Skalar) | `"success"` \| `"wrong_can_in_goal"` \| `"can_off_table"` \| `"timeout"` \| `"safety_stop"` \| `"manual_stop"` |
| `source` | `str` (Skalar) | `"real_teleop"` \| `"real_s0"` \| `"sim_mujoco"` \| `"sim_mock"` \| `"real_live"` |

### 5.2 Optionale Simulations-Wahrheitsfelder (`gt_*`, NUR Auswertung / Labels)
**WICHTIG:** `gt_*`-Felder existieren ausschließlich in der Simulation (`sim_mujoco` / `sim_mock`) zur Offline-Auswertung und für gelabelte Trainingsdaten — sie dürfen **niemals** als Eingabe für das Online-/Roboter-Netz verwendet werden:
- `gt_robot_xy_yaw`: `float32[T, 3]` `(x_m, y_m, yaw_rad)`
- `gt_cans_xy`: `float32[T, 4, 2]` Mittelpunkte der 4 Dosen `(x_m, y_m)`
- `gt_goals_xy`: `float32[2, 2]` Mittelpunkte Tor A & Tor B
- `gt_head_pan_tilt_deg`: `float32[T, 2]`
- `gt_can_in_pusher`: `bool[T, 4]` Kontakt-/Zangenflag je Dose

### 5.3 Headless Batch-Modus & Domain Randomization in `sim/` (für S1)
Die MuJoCo-Simulation stellt einen schnellen **Batch-/Headless-Generator ohne Echtzeitbremse** bereit, mit konfigurierbarer **Domain Randomization** über:
- Beleuchtung (Helligkeit, Schatten, Farbtemperatur),
- Farbjitter von Dosen, Tisch und Banden,
- Tisch-/Dosen-Reibung sowie Roboter-Schlupf,
- zufällige Startposen und `0..5` Störobjekte.

### 5.4 Regler-/Policy-Exporte (`exports/`)
- Wahrheitstabelle: `exports/<model_name>.csv` (`65.536` Zeilen, Header `code,action` für `code = 0..65535`).
- Zertifiziertes C99: `exports/<model_name>.c` (`0/65.536` Abweichungen ggü. CSV & ProveNet-Genom).
- Beweiszertifikat: `exports/<model_name>_cert.json` (Knotenzahl, ROM-Bytes, `PROVED`-Status aller Invarianten).
