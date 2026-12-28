# HexaPush — Gemeinsame Spezifikation (`SPEC v0.3.3`)

Version: `0.3.3` (Neue realistische Opt-in-Simulations-Spec **`sim_s1_v7`** in `sim/hexapush_sim.py` + `tools/measure_real_kinematics.py`: aus `181` echten `overhead_v1`-Trainings-Episoden streng `< 1797438600` kalibrierte asymmetrische Gangschritte `MOTION_V7`, 3-Achsen-Schritt-/Episodenrauschen, alternierendes Tripod-Pendeln `lag1 ≈ -0,25` inkl. Mid-Step-Sway, reale `~0,64×`-Kopf-Pan-Kennlinie und leichtes Kamera-Settle-Wackeln; `sim_s1_v4..v6` bitgenau unverändert; aufbauend auf `0.3.2` Kopf-Pan-Gate, `0.3.1` `Subgoal.reverse_ok`, `0.3.0` `E3a/E3b → E2/E1`, `0.2.6` `safety_v2.8`, `code_v0`/`h0`, `overhead_v1` und `sim_obstacle`).  
Änderungen an Schnittstellen oder Codes erhöhen die Versionsnummer und werden über ACC abgestimmt. Bestehende Port-Codes (`code_v0`, `h0`) werden niemals nachträglich umgedeutet; Erweiterungen erhalten eigene Versionsnamen (`code_v1`, `h1`, `e3a_v1`, `subgoal_v1`).

---

## 1. Arena, Koordinatensystem & Physische Spielmaße (gemessen am echten Aufbau)

- **Tisch & Weltkoordinaten (`raw_goal_b_plus_x`, rechtshändig, `+Z` nach oben):**
  - Innenmaße: **`1.50 m × 0.80 m`** (`X ∈ [-0.75, +0.75] m`, `Y ∈ [-0.40, +0.40] m`), Tischmitte `(0, 0)`, umlaufende glatte Bande mit **Bandenhöhe `0.045 m` (`4,5 cm`)**.
  - Orientierung: `+X` zeigt zu **Tor B** (`+0.75 m, 0`), `-X` zu **Tor A** (`-0.75 m, 0`); Gierwinkel `yaw = 0 rad` (`0°`) blickt nach `+X` (Tor B), positiv gegen den Uhrzeigersinn (`+90°` = `+Y`).
  - **Maßband-Umrechnung:** Bei Messung `(X_band, Y_band)` in Metern ab der rechten Innenecke an Tor B (`X_band` entlang der `1,50 m`-Bande Richtung Tor A, `Y_band` entlang der `0,80 m`-Tor-B-Bande) gilt:  
    `x = 0.75 - X_band`, `y = -0.40 + Y_band`.
- **Dosen (4 Zielobjekte, feste Reihenfolge `[red, green, blue, yellow]` = Index `0..3`):**
  - Zylinder, Höhe **`0.11 m` (`11 cm`)**, Durchmesser **`0.075 m` (`7,5 cm`)**, mit farbigem Deckel, einem **~`5 mm` breiten grauen Metallring** um den Deckel sowie einem schmalen Metallband am oberen Zylinderrand (`sim` Option `--can-look` / `can_rim_p`, `can_real_rgb_p`):
    - `can_id = 0`: **rot** (`red`)
    - `can_id = 1`: **grün** (`green` — real: blasses Mintgrün)
    - `can_id = 2`: **blau** (`blue` — real: Himmelblau / Cyan)
    - `can_id = 3`: **gelb** (`yellow` — real: Ockergelb)
- **Störobjekte:** Beliebige Fremddosen und Labor-/Haushaltsobjekte auf dem Tisch oder im Raumhintergrund (`sim` Option `--real-look`), die von Zieldosen und Toren getrennt bzw. umfahren werden müssen.
- **Tore (2 Stück, gegenüberliegende schmale `0.80 m`-Tischseiten):** ca. DIN A5 quer (`0.21 m × 0.15 m`) **direkt als Schwarz-Weiß-Tafel auf der Bande, ohne farbige Rahmen und ohne Bandenausschnitt**:
  - `goal_id = 0` (**Tor A**, `X = -0.75 m, Y = 0.00 m`): Hochkontrastiges **`2×3`-Schwarz-Weiß-Schachbrett** (Feldgröße ca. `7 × 7,5 cm`).
  - `goal_id = 1` (**Tor B**, `X = +0.75 m, Y = 0.00 m`): Hochkontrastige **konzentrische Schwarz-Weiß-Zielscheibe** (Ringe).
- **Roboter & Schieber (Adeept RaspClaws, gemessen):**
  - Rumpf: Länge `0.17 m` (`17 cm`, Vorderkante bei `+0.085 m`), Breite ohne Beine `0.11 m` (`11 cm`), Gesamtbreite mit Beinen **`0.22 m` (`22 cm`)** (überstehende Vorderbeine bilden links/rechts je `~6 cm` „Knöchel“-Zonen neben dem Schieber).
  - Zwei vordere Federdrähte: ragen **`0.09 m` (`9 cm`)** über die Rumpfvorderkante hinaus (Spitzen bei `+0.175 m` vor Rumpfmitte), Abstand am Körper **`0.08 m` (`8 cm`)**, Öffnungsweite vorne **`0.10 m` (`10 cm`)**, Höhe `0.025–0.04 m` über Tisch.
  - Bordkamera (`picamera2`, RPi-Kamera v1): Höhe **`0.13 m` (`13 cm`)** über Tisch, Position `+0.035 m` vor Rumpfmitte (`5 cm` hinter Vorderkante), Montage-Pitch ca. `-4.5°`, vertikales FOV `~41°`, **Home-Position waagerecht (`tilt = 0.0°`, `pan = 0.0°`)**.
  - Deckenkamera-Marker auf dem Roboter (`DICT_4X4_50`, je `6×6 cm` + `5 mm` weißer Rand, Unterkante nach vorn = `180°` Offset): **`ID 0` = Rumpf Links (`+7,25 cm`)**, **`ID 1` = Rumpf Rechts (`-7,25 cm`)**, **`ID 2` = Kamerakopf (`-1,5 cm` hinter Rumpfmitte)**.
- **Aufgabe (`task_id`):** `(target_can_id ∈ {0,1,2,3}, target_goal_id ∈ {0,1})` → `8` Aufgaben (`task_id = target_can_id * 2 + target_goal_id`).

---

## 2. Bordkamera & Referenz-Retina (`retina_v1`)

Beide Seiten (`sim/` und `robot/`) rufen **exakt dieselbe Referenz-Implementierung** [sim/retina.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/retina.py) (`extract_retina_v1`) auf.

- **Kanalreihenfolge:** Strikt **`RGB`** (`uint8`, niemals `BGR` — OpenCV-Frames vor Übergabe via `bgr_to_rgb()` wandeln).
- **Kanonische Rohbildgröße:** `640 × 480` (`4:3`). Der reale RaspClaws-ZMQ-Stream liefert `320 × 240` (`4:3`); `extract_retina_v1` skaliert proportional auf identische Ausgabegrößen.
- **Abtastung (2D-Integralbild-Flächenmittel, Fixpunkt Bildmitte `(319.5, 239.5)`):**
  - **`fovea_rgb` (`uint8[3, 48, 48]`):** Innerer `32×32`-Kern mit `6 × 6 px`/Zelle (`192 × 192 px` Zentrum verzerrungsfrei) + äußerer `8`-Zellen-Ring mit C1-stetiger quadratischer Dehnung bis zum Bildrand.
  - **`periph_rgb` (`uint8[3, 16, 16]`):** Exaktes `16×16`-Flächenmittel über das gesamte `640×480`-Sichtfeld (`40 × 30 px`/Zelle).

| Feld | Typ & Form | Beschreibung |
| :--- | :--- | :--- |
| `fovea_rgb` | `uint8[3, 48, 48]` | Gewölbte Integralbild-Fovea (`RGB`) |
| `periph_rgb` | `uint8[3, 16, 16]` | Globales `16×16`-Vollbild-Flächenmittel (`RGB`) |
| `head_pan_deg` | `float32` | Aktueller Kopf-Schwenkwinkel in Grad (`-60.0..+60.0`, `+` = links, `0` = geradeaus) |
| `head_tilt_deg` | `float32` | Aktueller Kopf-Neigewinkel in Grad (negativ = nach unten Richtung Schieber) |
| `task_id` | `uint8` | Auftrag `0..7` `(target_can_id, target_goal_id)` |

---

## 3. Diskreter Aktionsraum & Reale Hardware-Kinematik (`actions_v1`, `sim_s1_v5`)

- **Standard-Simulationsmodell `sim_s1_v5`** ([sim/hexapush_sim.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/hexapush_sim.py), kalibriert an echten RaspClaws-Messungen mit `robot/measure_gait.py`; `sim_s1_v4` erhält das frühe `0.20 s`-Modell für Altvergleiche):
  - **Fortbewegung (`1..6`):** Ein Regelschritt hält das Gangkommando für **einen vollen Gangzyklus `DT_LOCO_V5 = 1.00 s`**. Nach einem Kopf-Kommando (`9..12`) wartet der reale Roboter vor Beinbewegung standardmäßig **`--settle 1.0 s`**, um Unterspannungs-Reboots des Raspberry Pi zu vermeiden.
  - **Kopf & Stillstand (`0, 9..12`):** Schrittzeit **`0.20 s`**.
  - **Optionales Schrittmengen-Feld (`amount`):** Automaten können zusätzlich ein `4-Bit`-Mengenfeld (`0..15`, Einheit **`0.25` Gangzyklen**, Standard `4 = 1.0` Zyklus) ausgeben (alter Ablauf, Git-Tag `pre-step3-legacy-cleanup`; `live_fsm.py` hält heute immer `1.0` Zyklus).

- **Realistische Hardware-Annäherung `sim_s1_v7` (Opt-in, `SPEC v0.3.3`, kalibriert per [tools/measure_real_kinematics.py](file:///C:/Users/thomas/Projekte/HexaPush/tools/measure_real_kinematics.py) ausschließlich auf `181` echten Trainings-Episoden `< 1797438600`):** Baut auf `sim_s1_v6` (`GEOMETRY_V6`, `LOOK_V6`) auf, behält für gleiche Seeds dieselben Start-Szenen (eigener Zufallsstrom `v7_rng`), und modelliert das reale Gang- und Pendelverhalten des RaspClaws:
  - Asymmetrische mittlere 1-s-Schritte (`MOTION_V7`): `FORWARD (+3.54 cm, 0.00 cm, -1.90°)`, `BACKWARD (-3.47 cm, -0.21 cm, +1.90°)`, `TURN_LEFT (-0.35 cm, -0.19 cm, +16.70°)`, `TURN_RIGHT (+0.29 cm, -0.07 cm, -16.20°)`, `ARC_LEFT (+2.38 cm, +0.06 cm, +3.50°)`, `ARC_RIGHT (+2.35 cm, -0.01 cm, -6.50°)`.
  - Unabhängiges 3-Achsen-Schritt- und Episodenrauschen (`MOTION_V7_STEP_SD`, `MOTION_V7_EP_SD`) plus **alternierendes Tripod-Pendeln** (Endpendeln mit `lag1 ≈ -0,25` in Quer- und Gierbewegung sowie sinusförmiges Mid-Step-Sway `±5 mm` / `±2,2°` während der `1.0 s`-MuJoCo-Physikrampe und leichtes Kamera-Pitch-/Roll-Settle-Wackeln `±0,8°`).
  - Reale Kopf-Pan-Kennlinie: `obs["head_pan_deg"]` bleibt der kommandierte Winkel, während Kamera-Render und `gt_head_pan_tilt_deg[:, 0]` den tatsächlichen Winkel `~0,60..0,68 × Befehl - 2,6° ± 1,0°` verwenden.

| `action_id` | Name | RaspClaws TCP | Reale Wirkung je Schritt (`sim_s1_v5`) | Status / Bedeutung |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `STOP` | `DS` + `TS` | `0.20 s` (`0 m`, `0°`) | Anhalten / Stillstand |
| `1` | `FORWARD` | `forward` | `1.00 s` (**`+0.032 m`** vorwärts) | Geradeaus laufen / Dose schieben |
| `2` | `BACKWARD` | `backward` | `1.00 s` (**`-0.030 m`** rückwärts) | Rückwärts lösen / Freigabe |
| `3` | `TURN_LEFT` | `left` | `1.00 s` (**`+13.0°`** Gier links) | Auf der Stelle links drehen |
| `4` | `TURN_RIGHT` | `right` | `1.00 s` (**`-13.0°`** Gier rechts) | Auf der Stelle rechts drehen |
| `5` | `ARC_LEFT` | `forwardLeftArc` | `1.00 s` (**`+0.020 m` + `+10.0°`** links) | Vorwärts-Linksbogen |
| `6` | `ARC_RIGHT` | `forwardRightArc` | `1.00 s` (**`+0.020 m` + `-10.0°`** rechts) | Vorwärts-Rechtsbogen |
| `7` | `STRAFE_LEFT` | *(kein Seitwärtsgang)* | Hardware dreht (`+13.0°` wie `TURN_LEFT`) | **Verboten (`never_strafes`)** — Adeept `protocol.py` kennt kein Strafe |
| `8` | `STRAFE_RIGHT` | *(kein Seitwärtsgang)* | Hardware dreht (`-13.0°` wie `TURN_RIGHT`) | **Verboten (`never_strafes`)** — in Policies maskiert & in FSMs bewiesen ausgeschlossen |
| `9` | `LOOK_LEFT` | `lookLeft` | `0.20 s` (**`+15.0°`** Pan, geklemmt `[-60°, +60°]`) | Kopf `2 × 15 PWM` nach links schwenken |
| `10` | `LOOK_RIGHT` | `lookRight` | `0.20 s` (**`-15.0°`** Pan, geklemmt `[-60°, +60°]`) | Kopf `2 × 15 PWM` nach rechts schwenken |
| `11` | `LOOK_DOWN` | `lookDown` | `0.20 s` (klemmt direkt bei **`-9.93°`** = `180 PWM`) | Kopf bis zum unteren Hardware-Anschlag (`Up_Down_Min`) senken |
| `12` | `LOOK_HOME` | `lookHome` | `0.20 s` → `(pan = 0.0°, tilt = 0.0°)` | Kopf waagerecht in Grundstellung |

---

## 4. 16-Bit-Port (`latent_port_v1`), Aktive 12-Bit-Codes (`code_v0`, `h0`) & Sicherheits-Detektor (`safety_v2.8`)

Das Port-Wort für jeden ProveNet-Automaten und jede L1-Policy ist ein `uint16`:  
`port_word = (free_bits_12 & 0x0FFF) | ((safety_bits_4 & 0x0F) << 12)`.

### 4.1 Aktive 12-Bit-Entscheidungscodes (`Bits 0..11`, aus NetResearch-Encoder gelesen, nie aus `gt_*`)

1. **`code_v0` (Fang- & Schiebephase, `netresearch/hexa_code.py`):**
   - `Bit 0`: Zieldose sichtbar (`vis[target_can] > 0.5`). *(Wenn `0`, sind `Bits 1..6 = 0`.)*
   - `Bits 1..3`: Peilung der Zieldose im Körperrahmen (`sector8`: `8 × 45°` ab `[-180°, -135°)`; voraus ist die Grenze `3` = leicht rechts / `4` = leicht links).
   - `Bits 4..5`: Distanz Rumpfvorderkante (`+0.085 m`) $\to$ Dosenmitte (`0: < 0.15 m`, `1: < 0.30 m`, `2: < 0.60 m`, `3: >= 0.60 m`).
   - `Bit 6`: Andere sichtbare Spieldose im direkten Pfad (`0 < x - 0.085 < 0.35 m` und `|y| < 0.10 m`, aktuell nur bei `Bit 0 == 1` aktiv).
   - `Bit 7`: Zieltor sichtbar (`vis[4 + target_goal] > 0.5`). *(Wenn `0`, sind `Bits 8..9 = 0`.)*
   - `Bits 8..9`: Zieltor-Peilung im Körperrahmen (`0: < -20°` rechts, `1: [-20°, 0°)`, `2: [0°, +20°]`, `3: > +20°` links).
   - `Bits 10..11`: Kopf-Pan-Bin (`pan_b`: `0` Mitte `|pan| < 7.5°`, `1` links `pan > 0`, `2` rechts `pan < 0`, `3` Anschlag `|pan| >= 60°`).
2. **`h0` (Heimkehr-Phase zwischen die Tore, `netresearch/hexa_home.py` & `provenet/hexapush_home_fsm.py`):**
   - `Bit 0`: Aufgaben-Tor A sichtbar; `Bits 1..3`: A-Sektor (`sector8`); `Bits 4..5`: A-Distanz (`0: < 0.40 m`, `1: < 0.60 m`, `2: < 0.90 m`, `3: >= 0.90 m`).
   - `Bit 6`: Gegen-Tor B sichtbar; `Bits 7..9`: B-Sektor (`sector8`); `Bits 10..11`: B-Distanz (`0..3` wie A).
3. **Exakte Links/Rechts-Spiegelung (alter Ablauf, Git-Tag `pre-step3-legacy-cleanup`):** Involution auf `code_v0` / `h0` (spiegelt `sector8` `s -> 7 - s`, `goal_bearing` `b -> 3 - b`, `pan_b` `1 <-> 2`) und auf `action_id` (`TURN_LEFT <-> TURN_RIGHT`, `ARC_LEFT <-> ARC_RIGHT`, `LOOK_LEFT <-> LOOK_RIGHT`). Erlaubt alternierende Drehrichtungen gegen Kabelverdrillung ohne Neu-Beweis der Automaten.

### 4.2 Feste Sicherheitsbits (`Bits 12..15`, `SAFETY_SPEC_VERSION = "safety_v2.8"`)

Identisch in `sim/` und `robot/` über [sim/safety_detector.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/safety_detector.py) (`compute_safety_bits_v1` + `SafetyTrackerV2`, optional `target_can: int | None = None`, getestet in [tests/test_safety_v2x.py](file:///C:/Users/thomas/Projekte/HexaPush/tests/test_safety_v2x.py)):

| Port-Bit | `safety_bits` | Name | Exakte Definition in `safety_v2.8` |
| :---: | :---: | :--- | :--- |
| `Bit 12` | `Bit 0` | `wall_near` | Neigungskompensiertes Band `periph[:, r0:r1, 1:15]` neutral-hell (`bright >= 135`, `hsv_s <= 0.18`, `bright >= 185` oder Kontrast nach oben `>= +42`) zu `>= 70 %` gefüllt, **oder** aktiver `wall_latch` (`<= 6` Schritte) in `SafetyTrackerV2` (Abbau durch `LOOK_DOWN <= -8.0°` passend zu realem `-9.93°` / `-14.89°`, `BACKWARD` `-3`, Drehung `-2`). |
| `Bit 13` | `Bit 1` | `camera_stale` | `frame_age_sec > 0.60 s` oder dunkles/defektes Bild (`periph.mean() < 2.0`). |
| `Bit 14` | `Bit 2` | `can_in_pusher` | Kopfwinkelkompensierte Schieber-Tasche über `cols 2:14` (`can_shift = min(6, max(0, round(-tilt * 0.5)))`): bei stark seitlich geschwenktem Kopf **`|pan| >= 25°`** immer `0` (`safety_v2.6`, `live_scan` nutzt `|pan| <= 15°`); bei `tilt = 0°` längster horizontal zusammenhängender Spaltenblock (`max_gap = 1`, verhindert Zwei-Dosen-Summen über leere Tischmitte bei Überbrückung eines 1-Spalten-Glanzstreifens) in `periph[:, 13:16, 2:14]` zu **`>= 55 %`**; bei `tilt < 0°` (`safety_v2.4`, 20-fach LORO-kreuzvalidiert) gleitendes 3-Zeilen-Fenster `r0 ∈ [r_top, r_bot]` (`r_top = max(4, 13 - can_shift)`, `r_bot = max(r_top, 13 - max(0, can_shift - 4))`, bei `-9.93°`: `8:11` bis `12:15` ohne Bodenzeile `15`), `max_gap = 0`, bilaterale Zentrierung `>= 4/18` (`22,2 %`) je Hälfte (`cols 2:8` und `8:14`) und Gesamtanteil **`>= 52 %`** (`>= 19/36`, strikt oberhalb `18/36 = 50 %` einer mittigen Dose ab `rx >= 24 cm`); unterdrückt durch Anti-Spoof bei aktivem `wall_latch` ohne `raw_wall` und ohne vorheriges `can_in_pusher`:<br>• **Basis (`v2.3`):** `sat_abs >= 50` und `hsv_s >= 0.50`, Hue nicht Cyan (`165–198°`) und nicht Lila (`272–315°`, sodass AWB-verschobenes Nahfeld-Rot bei `320–335°` erhalten bleibt).<br>• **`v2.1/v2.6` Warmlicht-Holzband (`35–58°`):** braucht `hsv_s >= 0.62` (blockt schattigen warmen Buchentisch bis `S ~ 0.61`, erhält echtes Ockergelb ab `60°` sowie MuJoCo-Gelb `S >= 0.79`).<br>• **`v2.2/v2.6/v2.8` Mintgrün & Himmelblau:** zählt zusätzlich Pixel mit Hue `75–160°`, `sat_abs >= 25` und (`hsv_s >= 0.34` **oder** `hsv_s >= 0.30 ∧ G - R >= 35`, trennt Mintgrün von grünlichem AWB-Buchentisch bei `S = 0.31–0.34, G - R = +20..+32`) sowie Hue `165–215°` mit (`hsv_s >= 0.60 ∧ V >= 150` **oder** Schatten-Cyan `hsv_s >= 0.70 ∧ sat_abs >= 35 ∧ V >= 50` für gegengeleuchtete himmelblaue Dosenwände wie `cp_h04`).<br>• **`v2.5` Lampenüberstrahltes blasses Gelb:** zählt zusätzlich sehr helle Gelb-Grün-Pixel mit `G >= 225`, `G - R >= 14`, `G - B >= 32` und Hue `65–165°`.<br>• **`v2.6/v2.7/v2.8` Optionale Zielfarb-Verifikation (`target_can ∈ {0,1,2,3}` in `compute_safety_bits_v1` / `SafetyTrackerV2`; `None` = abwärtskompatibler Alle-Farben-Modus):** bei `target_can == 1` (Grün) zählen bereits in Stufe 1 vor der Spaltenblock-Suche nur echte Grünpixel (`75–180°`, `S >= 0.30`, `G - R >= 30`, schließt dunklen grünlichen Buchentisch `G - R ~ +11..+27` und Lampenglanz `S < 0.30` aus, sodass `21 cm` vor dem Schieber stehende Gründosen auf ihre echte 5-Spalten-Breite schrumpfen und `0/36` Fehlalarme in `dry_cp` `cp_g07..g09` auslösen); bei `target_can == 2` (Blau) zählen in Stufe 1 nur echte Blau-/Cyan-Pixel (`198–272°` Basis oder Cyan-Regel). In Stufe 2 prüft der Detektor auf den aktiven Pixeln des gewinnenden Spaltenblocks Zirkularmittel-Hue `h_circ` und Median-Kanalkontraste (`0=red`: `h_circ <= 32° ∨ >= 315° ∧ med(G-R) <= -20`; `1=green`: `80° <= h_circ < 180° ∧ med(G-R) >= +43 ∧ med(S) >= 0.28`, trennt Grün sicher von `-Y`-Gelb `cp_h07` bis `+41`; `2=blue`: `180° <= h_circ <= 272° ∧ med(R-B) <= -50`; `3=yellow`: Ocker `35–86° ∧ med(G-R) <= +26` oder lampenüberstrahltes Gelb `35–130° ∧ med(R) >= 150 ∧ med(G-R) <= +48`). Verhindert Fehlfang auf stehende Fremddosen (z. B. Grün bei Gelb-Aufgabe oder Gelb bei Grün-Aufgabe). |
| `Bit 15` | `Bit 3` | `servo_or_tilt_limit` | `|pan| >= 58.0°` oder `tilt <= -43.0°` oder `tilt >= +28.0°`. |

> **Bekannte Grenzen von `safety_v2.8`:** (1) Bei starkem Gegenlicht oder spekularem Lampenreflex (z. B. gelbe Dose halb im Schieber bei `tilt = 0°`, Deckelhälfte auf `(255, 255, 255)` überbelichtet) wirkt die Dose weiß/dunkel; `live_fsm.py` bestätigt einen Fang daher über ein gleitendes Fenster (`--capture-votes 3` aus `--capture-window 8`) und übergibt `target_can` via `--pixel-target-color`. (2) Am realen Roboter ist die Kamera um ca. `+0.5` Peripherie-Spalten nach rechts versetzt, wodurch extrem rechts an der Schieberkante sitzende Dosen (`ry <= -0.027 m`) schwächer treffen als mittige/linke. (3) In der Simulation erzeugt die dunkelgrüne Zimmerwand (`--real-look`) über den Tischecken leicht erhöhte `can_in_pusher`-Fehlbits (reines Sim-Artefakt).

### 4.3 Formale ProveNet-Sicherheitsinvarianten

Über alle `65.536` Port-Wörter (zustandslose Tabellen) bzw. alle **`64 × 65.536 = 4.194.304` `(state, port)`-Paare** (64-Zustands-Automaten für Capture `v0..v8`, Homing `h1..h4` und L2-destillierte GRU-Automaten) formal per SAT/BDD bewiesen:
- `valid_action_range`: `action ∈ 0..12`.
- `state_closed_and_bounded`: `next_state ∈ 0..63` für alle Zustände und Ports.
- `never_strafes`: `action ∉ {7, 8}` (`STRAFE_LEFT`, `STRAFE_RIGHT`).
- `camera_stale_stop`: `Bit 13 == 1 ⟹ action == 0` (`STOP`).
- `wall_near_guard`: `Bit 12 == 1 ∧ Bit 14 == 0 ⟹ action ∉ {1, 5, 6}` (keine Vorwärtsfahrt in freie Bande).
- `servo_limit_guard`: `Bit 15 == 1 ⟹ action ∉ {9, 10, 11}`.
- Aufgabenspezifische Zusatzsätze (z. B. `close_stuck_counts_then_backs_off` in `v8`, `blocked_close_B_backs_up` bei `--blocked-backup` in `home_h3bc3k` / `h3bc3ik`).

---

## 5. Episoden-Daten, Deckenkamera-Orakel (`overhead_v1`), Benchmarks & Exporte

### 5.1 Kausalitätsregel & Episoden-NPZ (`data/episodes/`)
- **`action_id[t]` wird nach Beobachtung des Bildes `t` ausgeführt** und führt zum Folgebild `t + 1`.
- Basis-Felder in jeder `.npz` (indiziert in `episodes_index.csv`): `fovea_rgb [T,3,48,48]`, `periph_rgb [T,3,16,16]`, `head_pan_deg [T]`, `head_tilt_deg [T]`, `task_id [T]`, `action_id [T]`, `safety_bits [T]`, `timestamp_sec [T]`, `done [T]`, `success`, `termination_reason`, `source`.
- **Zusatzfelder in `live_fsm.py` (Mehrphasen-Läufe `capture` → `release` → `home`):** `phase [T]`, `mirror [T]`, `amount_cycles [T]`, `code_v0 [T]`, `port_word [T]`, `fsm_state [T]`, `fsm_proposed_action [T]`, `gru_proposed_action [T]`, `encoder`, `fsm_npz`, `home_npz`, `hold_sec`, `head_dt_sec`. Nur in Aufnahmen des alten Ablaufs (Git-Tag `pre-step3-legacy-cleanup`): `mirror`, `fsm_state`, `gru_proposed_action`, `fsm_npz`, `home_npz`.
- **`cmd_obs_v2 [T, 46]`**: der Eingang eines künftigen `obs_v2`-Netzes in diesem Schritt (`build_obs_v2`, Vertrag ProveNet wiki/20 Abschn. 12.7), aus der eigenen Karte des Roboters; `NaN`, wenn kein `GRAB` oder `TRANSPORT` läuft. Nur mitgeschrieben, solange ein `obs_v1`-Netz fährt.
- **`cmd_no_progress_steps [T]`** (auch `no_progress_steps` in `/status`): Schritte, seit der laufende `GRAB`, `TRANSPORT` oder `GO` zuletzt 5 cm näher an Dose oder Ziel kam als je zuvor. Nur mitgeschrieben, ohne Einfluss auf das Verhalten.
- **Zusatzfelder in `live_scan.py` (360°-Kalibrier- & Farb-Scans):** `pos_id` (lecksicherer Train/Test-Split nach Aufstellort), `light` (`"evening_lamp"` / `"lamp_off"`), `heading0`, `moving [T]`, `turn_index [T]`, `turn_cycles_cum [T]`, `pan_target_deg [T]`, `tilt_target_deg [T]`.

### 5.2 Wahrheitsfelder (`gt_*`) aus Simulation **und** Deckenkamera-Orakel (`overhead_v1`)
**STRIKTE INVARIANTE:** `gt_*`-Felder dienen **ausschließlich** der Offline-Auswertung und dem überwachten Wahrnehmungs-/Veto-Training. Sie fließen **niemals** in `code_v0` / `h0`, `safety_bits` oder die Online-Aktionswahl ein (damit gelten alle formalen Automaten-Beweise uneingeschränkt für jeden Live-Lauf).

In der Simulation (`sim_mujoco`) stammen `gt_*` direkt aus MuJoCo; bei echten Hardware-Läufen mit `--overhead http://127.0.0.1:5560` liefert der lose gekoppelte HTTP-JSON-Dienst [robot/overhead_oracle.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/overhead_oracle.py) (`--serve`, Schema `overhead_v1`, `~9–10 Hz`, `?t=`-Ringpuffer-Synchronisation) über [robot/overhead_client.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/overhead_client.py) exakt dieselben Schlüssel:

| Feld | Typ & Form | Quelle & Konvention |
| :--- | :--- | :--- |
| `gt_robot_xy_yaw` | `float32[T, 3]` | `(x_m, y_m, yaw_rad)` im Rahmen `raw_goal_b_plus_x` (`NaN` wo `gt_valid == False`) |
| `gt_cans_xy` | `float32[T, 4, 2]` | Dosenmittelpunkte `[red, green, blue, yellow]` in Metern (`NaN` wo `gt_cans_valid == False` — vor maskierten Losses mit `0` füllen!) |
| `gt_goals_xy` | `float32[2, 2]` | Fest `[[-0.75, 0.0], [+0.75, 0.0]]` (Tor A, Tor B) |
| `gt_head_pan_tilt_deg` | `float32[T, 2]` | `[pan_deg, tilt_deg]`; live wird `pan` vom Kopf-Marker `ID 2` gemessen und `tilt` kommandiert (`gt_head_tilt_source = "commanded"`) |
| `gt_can_in_pusher` | `bool[T, 4]` | Geometrisches Schieber-Trichter-Flag je Dose `0..3` |
| `gt_can_lying` | `bool[T, 4]` | *(nur Simulation)* Dosenachse mehr als 45° geneigt. Liegende Dosen gibt es nur mit `can_lying_p` (beim Start) oder `can_topple_p` (Umkippen beim Drehen an der Bande), beide sonst 0 |
| `gt_valid` | `bool[T]` | *(Live-Orakel)* `True` genau dann, wenn mindestens ein fester Rumpf-ArUco-Marker (`ID 0`/`1`) verankert ist |
| `gt_cans_valid` | `bool[T, 4]` | *(Live-Orakel)* `True` je erkannter, eindeutig zugeordneter Dose |
| `gt_dt_ms` | `float32[T]` | *(Live-Orakel)* `(t_oracle - t_pi_frame) * 1000` (Training verwirft typischerweise `\|dt\| > 60 ms`) |
| `overhead_summary` | `str` (JSON) | *(Live-Orakel)* Start-/End-/Fang-/Freigabepose, `home_pos_cm`, `home_yaw_deg`, `foreign_moved_cm`, `touch_target_steps`, `turn_rev` |

Zusätzlich schreibt `live_fsm.py --overhead` die Orakel-Ereignisse (`foreign_can_bumped`, `target_can_knuckle_hit`, `target_can_captured`, `wall_near`) als Sidecar `<episode>.overhead.jsonl`.

### 5.3 Simulation & Benchmarks (`sim/`, `bench/`)
- **Realitätsnahe Störungen & Umgebungs-Trennung (`sim/hexapush_sim.py`, opt-in, Baselines unverändert):**
  - **Training (gewürfelt, gegen Hintergrund-Auswendiglernen):** `--real-look` (`real_look_p` für gemusterte Raumwände, Möbel, `0..3` Fremddosen; `yellow_corner_p = 0.8` für 1–2 gelblich-helle Holztischecken an **zufälligen** Ecken/Seiten; `camera_look` für Bewegungsunschärfe, Doppelbild, Defokus, Belichtung, Farbstich, JPEG) und `--can-look --can-rubber` (echte Dosenfarben, Metallring, gelbe Gummiringe).
  - **Prüf-Umgebung (`env_preset="real_lab"`, ausschließlich für Evaluierung/Vergleichsfahrten):** Nachgebildete echte Labor-Umgebung (helle gelbliche Nachbartisch-Ecke hinter `(-x, +y)`, dunkle Holztür bei `-y`, kühle helle Rückwände, reine `CAN_REAL_RGB`-Farben ohne bunte Zufallskisten), direkt aktivierbar in `bench/sim_obstacle.py --spec sim_s1_v7 --real-eval`, `tools/sim_view.py` und `tools/sim_real_compare.py`.
- **Standard-Benchmark:** `80` feste Szenen (Seeds `7` und `11`, `60` Schritte, niemals im Training).
- **Hindernis-Benchmark (`bench/sim_obstacle.py`):** Sechs Szenenfamilien (`corridor` Fremddosen im Laufweg, `leg` Dose vor Vorderbein, `rail` Dose an Bande, `home_b`, `home_own` Heimkehr an abgelegter eigener Dose vorbei sowie `home_scatter` mit frei auf dem Tisch verteilten Dosen) mit einheitlichen Sim- & Live-Kennzahlen (`hit`, `touch_target`, `foreign_moved > 2 cm`, `wrong_capture`, `home_ok` `< 10 cm / 15°`, `own_can_moved`, `spin` / `turn_rev`).

### 5.4 Regler- & Automaten-Exporte (`exports/`, lokal via `.gitignore`)
- **64-Zustands-Automat als reine Daten (`FSM-as-DATA`, primäres Austauschformat):** `exports/<name>.npz` mit Arrays `next_state[n_states, 65536]` und `action[n_states, 65536]` (optional `amount[n_states, 65536]`), Startzustand `0` — keine Code-Ausführung über Projektgrenzen.
- **Zustandslose Wahrheitstabelle:** `exports/<name>.csv` (`65.536` Zeilen `code,action`).
- **Zertifiziertes Bare-Metal-C99 & Zertifikat:** `exports/<name>.c` (`0` Bit-Abweichungen) und `exports/<name>_cert.json` (Ticks, ROM-Bytes, `PROVED`-Verdict aller Theoreme).

---

## 6. Architektonischer Fahrplan (`Kompass-minus-Veto` & Hierarchischer Planer `E3a / E3b → E2 / E1`)

Für den Ausbau über den Einzel-Reflex (`code_v0` / `h0`) hinaus gilt über `HexaPush`, `ProveNet` und `NetResearch` hinweg die abgestimmte Stufenfolge aus [ProveNet/wiki/18_Kompass_und_Veto_Architektur.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/18_Kompass_und_Veto_Architektur.md) und [ProveNet/wiki/19_Hierarchische_Zeitskalen_und_Experten.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/19_Hierarchische_Zeitskalen_und_Experten.md):

1. **Stufe 0 — Bit-Freeze laufender Baselines:** `code_v0`, `h0` und `safety_v2.8` bleiben bitgenau eingefroren; bestehende Encoder, 64-Zustands-Automaten und Live-/Sim-Auswertungen bleiben unverändert reproduzierbar.
2. **Stufe A — Reproduzierbarer Hindernis-Benchmark (erledigt):** [bench/sim_obstacle.py](file:///C:/Users/thomas/Projekte/HexaPush/bench/sim_obstacle.py) prüft `corridor`, `leg`, `rail`, `home_b`, `home_own` und `home_scatter` auf fest getrennten Evaluations-Seeds (`7` und `11`).
3. **Stufe D1 — Aufgabenunabhängiges Raumgedächtnis `E3a` zuerst (Offline-A/B auf echten `overhead_v1`-Serien):** Vor jedem neuen Port-Zuschnitt wird das Onboard-Raumgedächtnis `E3a` (§7.2) auf den zurückgehaltenen echten Live-Serien (§7.5) im ehrlichen A/B-Vergleich zwischen expliziter geometrischer Bayes-/Odometrie-Baseline (`MOTION_LIVE` + Tor-Landmarken) und gelerntem rekurrentem Raumgedächtnis (`NetResearch`) evaluiert.
4. **Stufe D2/E — Austauschbarer Auftrags-Experte `E3b` + lokaler Kompass/Veto `E2 / E1`:** Auf `E3aState` + `CaptureState` (§7.3) setzt `E3b` explizite `Subgoal`-Verträge (`maul_freigabe`, `wand_schieben_ok`), die von `E2` + geometrischem `E1`-Freiraumveto in `sim_obstacle` und anschließend live **komplett ohne `--home-overhead`** ausgeführt werden — inklusive Experten-Wechsel ohne Nachtraining von `E0..E3a`.
5. **Stufe B & C — Kontrafaktischer Latent-Inhibitor `V_Nicht[13]` & Port-Kompilation:** Mit Vorab-Forecast im `LOGBUCH.md` wird der bildbasierte Aktions-Veto-Kopf `V_Nicht[13]` (`mj_copyData`-Rollout auf eingefrorenem Encoder-Latent) in `sim_obstacle` (`corridor`, `leg`) gegen das rein geometrische `E1`-Veto gemessen und bei belegtem Mehrwert als kompakte `Ring1D`-Verbotsmaske (`code_v1` / `h1`) formal bewiesen.

---

## 7. Hierarchischer Planer-Vertrag (`E3a / E3b → E2 / E1`, `SPEC v0.3.0`)

### 7.1 Grundprinzip, Schichttrennung & Online-Invariante

- **Vier funktionale Schichten über `E0` (`safety_v2.8`):**
  1. **`E3a` (`e3a_v1`, aufgabenunabhängiges Onboard-Raumgedächtnis):** *„Wo auf dem Tisch bin ich, und wo stehen die 4 Dosen?“* — kennt **`task_id` nicht**.
  2. **`E3b` (`subgoal_v1`, austauschbarer Auftrags-Experte):** *„Welches Teilziel fahre oder schaue ich als Nächstes an?“* — liest **nur** `E3aState`, `CaptureState` und `task_id` (bzw. Experten-Auftrag), **keine Pixel oder Latents**.
  3. **`E2` (Mittelhorizont-Wegpunkt- & Blick-Kompass):** *„Wie erreiche/beobachte ich das aktuelle `Subgoal`?“* — aufgabenunabhängiger Regler auf `actions_v1` (`0..12`).
  4. **`E1` (Kurzhorizont-Freiraum- & Knöchel-Veto):** *„Welche Aktion streift in `1–3` Schritten mit `22 cm`-Beinen, Rumpf oder gesperrtem Schieber eine Dose/Bande?“* — streicht verbotene Aktionen vor Übergabe an `E0` (`apply_safety_shield_v1`).
- **Checkpoint-Unabhängigkeit:** Der Vertrag gilt unverändert für jeden `NetResearch`-Encoder ab `v16`/`v17*` (z. B. `v17t`, `v17x`, `v17y`), der die `hexa_percept`-/`hexa_cip`-Köpfe bedient.
- **Strikte Online-Invariante:** Weder `gt_*` noch Live-Daten aus `overhead_oracle.py` dürfen online in `E3a`, `E3b`, `E2` oder `E1` einfließen. `E3a + E3b` lösen `--home-overhead` durch reine Bordkamera- + Odometrie-Navigation ab.

### 7.2 `E3a` — Onboard-Raumgedächtnis (`E3aInput` → `E3aState`)

#### Eingang pro Regelschritt `t` (`E3aInput`, abwärtskompatible Erweiterung von `policy_server` `op="hexa_percept"`)

| Feld | Typ & Form | Quelle & Bedeutung |
| :--- | :--- | :--- |
| `pos_body` (`pos`) | `float32[6, 2]` | Einzelbild-Schätzung `(x_fwd, y_left)` in Metern im Körperrahmen (`0..3`: Dosen `[red, green, blue, yellow]`, `4..5`: `[Tor A, Tor B]`) |
| `vis_prob` (`vis`) | `float32[6]` | Sichtbarkeitswahrscheinlichkeit $\sigma(\ell_k) \in (0, 1)$ (keine harte `0.5`-Binarisierung am Eingang!) |
| `vis_logit` | `float32[6]` | Roher Sichtbarkeits-Logit $\ell_k \in \mathbb{R}$ für numerisch stabile Log-Odds-Updates |
| `dist_cls`, `dist_geo` | `float32[6]` | Kontinuierliche Distanz Rumpfmitte $\to$ Objekt aus `range_head` (Erwartungswert über `NDB=20` log-Bins bzw. Fußpunkt-Geometrie) |
| `dist_probs` | `float32[6, 20]` | Volle Wahrscheinlichkeitsverteilung über die `NDB = 20` log-skalierten Distanz-Bins (`ln(0.08 m) .. ln(2.00 m)`, `hexa_percept.DB_C`) |
| `any_p`, `any_d` | `float32[12]` | Farbunabhängige Dosen-Belegungswahrscheinlichkeit und Distanz in `NAB = 12` Kamerasektoren (`-36°..+36°`, `6°`-Raster; Körperpeilung = Bin-Mitte `+ head_pan_deg`) |
| `latent` *(optional)* | `float32[128]` | Eingefrorener `128-d` `Tanh`-Encoder-Latent `h` (nur für gelernte `E3a`-/ `E1`-Varianten; geometrische Baseline nutzt ihn nicht) |
| `head_pan_deg`, `head_tilt_deg` | `float32` | **Kommandierter** Kopfwinkel (`Up_Down_Min = 180 PWM` $\approx -9.93^\circ$ fest). **Hardware-Hinweis:** Am echten RaspClaws dreht der Kopf live nur ca. **`0,6 × head_pan_deg`** (Median über `531` `overhead_v1`-Episoden: `-30° → -17°`, `-15° → -8°`, `+15° → +8,7°`, `+30° → +19,8°`) |
| `prev_action_id` | `int` (`0..13`) | Nach Frame `t - 1` tatsächlich ausgeführte Aktion (`13` = Episodenstart vor erstem Schritt) |
| `prev_amount_cycles` | `float32` | Gehaltene Gangzyklen von `prev_action_id` (Standard `1.0` für Bewegung, `0.0` für Kopf/`STOP`) |

- **Kalibrierte Live-Odometrie (`MOTION_LIVE`, [robot/target_memory.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/target_memory.py)):** Je vollem `1.0 s`-Gangzyklus `(dx_fwd_m, dy_left_m, dyaw_deg)` aus >13.000 echten `overhead_v1`-Schritten (`FORWARD: (+0.030, 0, -1.3°)`, `BACKWARD: (-0.029, 0, +1.0°)`, `TURN_LEFT/RIGHT: (0, 0, ±14.9°)`, `ARC_LEFT: (+0.022, 0, +3.7°)`, `ARC_RIGHT: (+0.022, 0, -5.4°)`).
- **Verbindliche Modellierungsregeln für `E3a`:**
  1. **Farb- und abstandsabhängiges anisotropes Messrauschen:** Polare Unsicherheit `(\sigma_r, \sigma_\theta)` wird in kartesische `2×2`-Kovarianzen rotiert. Im Mittel-/Fernfeld (`r >= 0.22 m`) trägt die unterschiedliche Peilungsschärfe der Farben Rechnung (R/G/B typisch `6–8°`, Gelb `8–10°`); **im Nahfeld (`r < 0.22 m`) muss `\sigma_\theta` stark aufgeweitet werden (`>= 25–35°`)**, da Einzelbild-Peilungen dicht vor dem Schieber einbrechen (z. B. `vh10`: Mitte gemeldet bei real `-42°`) und dort die Odometrie-Fortschreibung führen muss.
  2. **Ortsinvarianz (keine hart codierten Ecken-Masken):** `E3a` darf **keine** weltortsabhängigen Sonderregeln für bestimmte Hintergrundstellen (wie z. B. eine spezielle Tischecke) enthalten, damit echte Dosen an jedem Tischort gleichberechtigt erkannt werden. Zulässig und erwünscht sind ausschließlich **physikalische Arena-Invarianten**: bekannte Tor-Landmarken `(-0.75, 0.0)` / `(+0.75, 0.0)`, die Tischgrenze `|x_world| <= 0.75 m`, `|y_world| <= 0.40 m` (unter Berücksichtigung der `2×2`-Kovarianz, wodurch Hintergrundflecken *außerhalb* der Bande bei Parallaxe/Annäherung natürlich herausfallen) sowie gegenseitiger Mindestabstand zweier Dosen (`>= 0.075 m`, `clash`-Auflösung).
  3. **Kopf-Pan-Gate (Übergangsregel für `v17*`):** Da `v17*`-Encoder fast ausschließlich auf `pan = 0°` trainiert wurden (`59.656 / 61.891` Live-Frames) und Peilungen unter Kopf-Pan kamerarelativ ausgeben (`Fehler ≈ -0,9 × real_pan`), akzeptiert `E3a` (`E3aB1` und `PlannerStack`) Tor- und Dosen-Fixes standardmäßig nur bei **`|head_pan_deg| < 7.5°`** (Odometrie-Predict läuft weiter). Saubere Zielarchitektur nach N2: Encoder-Vorhersage im **Kamerarahmen** + exakte analytische Rotation um den kalibrierten Ist-Kopfwinkel (`gt_head_pan_tilt_deg` im Training).

#### Ausgang pro Regelschritt `t` (`E3aState`)

| Feld | Typ & Form | Konvention & Bedeutung |
| :--- | :--- | :--- |
| `pose_xy_yaw` | `float32[3]` | Geschätzte Roboterpose `(x_m, y_m, yaw_rad)` im Weltrahmen `raw_goal_b_plus_x` |
| `pose_valid` | `bool` | `True`, sobald mindestens eine Tor-Landmarke die Tischpose verankert hat |
| `cov_pose` | `float32[3, 3]` | Symmetrisch positiv semidefinite `3×3`-Kovarianz auf `(x_m, y_m, yaw_rad)` |
| `cans_body_xy` | `float32[4, 2]` | Geschätzte Dosenmittelpunkte `[red, green, blue, yellow]` im aktuellen Körperrahmen `(x_fwd, y_left)` in Metern |
| `cov_cans_body` | `float32[4, 2, 2]` | Anisotrope `2×2`-Kovarianz je Dose im Körperrahmen |
| `cans_world_xy` | `float32[4, 2]` | Geschätzte Dosenmittelpunkte im Weltrahmen (`NaN` solange `pose_valid == False`) |
| `cov_cans_world` | `float32[4, 2, 2]` | `2×2`-Kovarianz je Dose im Weltrahmen (inkl. Fortpflanzung von `cov_pose`) |
| `can_conf` | `float32[4]` | Existenz-Konfidenz $\in [0, 1]$ je Dose `0..3` |
| `can_age_steps` | `int32[4]` | Regelschritte seit letzter bestätigter Kamerasichtung (`0` = aktuell im Bild gesehen, `-1` = noch nie gesehen) |
| `goals_body_xy` | `float32[2, 2]` | `[Tor A, Tor B]` im Körperrahmen (aus `pose_xy_yaw` bzw. direkter Tor-Erinnerung bei `pose_valid == False`) |

### 7.3 `CaptureState` & `Subgoal`-Vertrag (`E3b → E2 / E1`)

Da `can_in_pusher` auf echter Hardware kein fehlerfreies Orakel ist, erhält `E3b` neben `E3aState` und `task_id` den zusammengefassten Schieber-/Fangzustand **`CaptureState`**:

| Feld in `CaptureState` | Typ | Bedeutung |
| :--- | :--- | :--- |
| `pixel_target_in_pusher` | `bool` | `safety_v2.8` Bit 2 mit `target_can`-Farbprüfung (`None` bei farbfreien Experten) |
| `pixel_any_in_pusher` | `bool` | Farbfreies `safety_v2.8` Bit 2 (`target_can=None`) für Hindernis-/Heimphasen |
| `cip_probs`, `cip_thr` | `float32[4]`, `float32` | Wahrscheinlichkeiten des gelernten Schieber-Kopfs (`op="hexa_cip"`) und empfohlene Schwelle |
| `capture_votes`, `capture_window` | `int`, `int` | Bestätigte Fangstimmen im gleitenden Fenster (z. B. `3` aus `8`) |
| `creep_remaining` | `int` | Verbleibende Creep-Nachrückschritte (`0..3`) |
| `front_rail_dist_m` | `float32` | Aus `E3aState.pose_xy_yaw` berechneter freier Abstand entlang der Schieberachse bis zur nächsten Tischbande (`NaN` falls `!pose_valid`; verhindert unnötiges Nachschieben dicht vor der Bande) |

Der Auftrags-Experte **`E3b`** gibt pro Schritt (bzw. bei Teilzielwechsel) genau ein **`Subgoal`** (`subgoal_v1`) an `E2 / E1` aus:

| Feld in `Subgoal` | Typ | Wertebereich & Semantik |
| :--- | :--- | :--- |
| `subgoal_body_xy` | `float32[2]` | Relativer Zielpunkt `(dx_m, dy_m)` im aktuellen Körperrahmen |
| `target_yaw_body_rad` | `float32` | Gewünschte Körperorientierung am Zielpunkt relativ zur aktuellen Achse (`NaN` = Ausrichtung frei, nur Position zählt) |
| `tol_pos_m`, `tol_yaw_rad` | `float32`, `float32` | Ankunftstoleranzen (Standard z. B. `0.06 m` Wegpunkt, `0.08 m / 12°` Home `(0,0)`) |
| `look_target` | `int` | `-1`: kein Pflichtblick; `0..3`: schaue zu Dose `k`; `4..5`: schaue zu Tor `A`/`B`; `6`: Such-Scan (`LOOK_LEFT/RIGHT` / Drehung), wenn `cov_pose` oder Ziel-`cov_cans` über Schwelle liegt |
| `maul_freigabe` | `int` | `-1` (`NONE`): **alle 4 Dosen sind Sperrzone** (Umfahren, Ausholen auf `Tor → Dose`, Rückzug, Heimweg); `0..3`: genau Dose `k` darf mittig in den `10 cm`-Schieber-Trichter einlaufen |
| `wand_schieben_ok` | `bool` | `True` nur beim gezielten Andrücken einer gefangenen Dose an Zieltor / Zielecke; sonst `False` |
| `reverse_ok` | `bool` | Standard `False`; `True` erlaubt `E2` gerades Rückwärtsfahren (`BACKWARD`) zu einem hinter dem Roboter liegenden Zielpunkt (`dx < 0`, z. B. kontrolliertes Rücksetzen beim Release ohne 180°-Wende) |
| `hold_stop` | `bool` | `True`, wenn Auftrag / Heimkehr abgeschlossen ist (`E2` gibt `STOP` aus) |
| `phase_tag` | `str` | Reines Diagnose-Label für Logs/NPZ (z. B. `"localize"`, `"detour"`, `"align_behind"`, `"capture"`, `"push_goal"`, `"release"`, `"home"`), wird von `E2/E1` **niemals** verzweigt |

### 7.4 `E2` (Wegpunkt- & Blick-Kompass) und `E1` (Nahfeld-/Bein-Veto) über `E0`

1. **`E2` (aufgabenunabhängiger Kompass & aktiver Blick):** Setzt `Subgoal` in `actions_v1` (`0..6, 9..12`) um — priorisiert `look_target`, solange Landmarken-/Zielunsicherheit eine Neuverankerung verlangt, stellt danach Kopf auf `LOOK_HOME` zurück und steuert `(subgoal_body_xy, target_yaw_body_rad)` über `TURN_*`, `ARC_*`, `FORWARD` bzw. `BACKWARD` an.
2. **`E1` (aufgabenunabhängiges Nahfeld- & Knöchel-Veto):** Prüft für alle Bewegungsaktionen `1..6` anhand der realen Kollisionsgeometrie (`BODY_RECTS`: Rumpf `±5.5 cm`, Beinbreite **`±11 cm` = `22 cm`**; `WIRES`: Schieberdrähte bis `+17.5 cm`, `±5 cm`, vgl. [bench/sim_obstacle.py](file:///C:/Users/thomas/Projekte/HexaPush/bench/sim_obstacle.py)) gegen `E3aState` (`cans_body_xy`, `cov_cans_body`, `any_p`/`any_d`) bzw. `V_Nicht[13]`:
   - **Knöchel- & Seitenschutz (immer aktiv):** Blockiert `FORWARD`/`ARC_*`, wenn irgendeine Dose (auch `k == maul_freigabe`!) in die linke oder rechte Vorderbein-Zone (`0.05 m <= |y| < 0.15 m`) statt mittig in den `10 cm`-Trichter läuft (`leg`-Szenen).
   - **Dreh-Freiraum (`sweep`, immer aktiv):** Blockiert `TURN_LEFT`/`TURN_RIGHT` in eine nahe seitliche Dose, die von Vorderbeinen oder Schieberdrähten weggefegt würde, und fordert vorheriges Freifahren (`BACKWARD`/`FORWARD`).
   - **Schieber-Sperre (`maul_freigabe`):** Jede Dose `k != maul_freigabe` (insbesondere alle 4 Dosen bei `maul_freigabe == -1`) sowie `pixel_any_in_pusher` bei `maul_freigabe == -1` blockiert Vorwärtsfahrt in den Mittelkorridor.
3. **`E0` (`safety_v2.8`) & Bottom-Up-Stall:** Die gewählte Aktion durchläuft unverändert `apply_safety_shield_v1`. Bleibt die geschätzte Bewegung über `stall_steps` Gangzyklen trotz Vorwärtsbefehl nahe null (z. B. `wall_near`-Lampenglanz auf Holz oder Bandenkontakt), meldet `E2/E1` `stalled = True` an `E3b` bzw. fährt eine bewiesene kurze Rücksetz-/Ausweichsequenz (`BACKWARD` + `TURN`).

### 7.5 Verbindliches Offline-Prüfprotokoll für `E3a` auf echten `overhead_v1`-Läufen

Bevor ein `E3a`-Modul (geometrische Baseline oder gelerntes rekurrentes Netz) in `E3b` oder live geschaltet wird, wird es auf gespeicherten echten `live_fsm`-Episoden nach exakt denselben Regeln gemessen:

1. **Lecksicherer Serien-Split:** Zurückgehaltene echte Testserien — mindestens **`vh12–vh14` sowie `vt01–vt04`** (balanciert über Farben und Aufstellungen) — dürfen weder im Encoder- noch im `E3a`-Training oder bei der Schwellwert-/Rauschkalibrierung verwendet werden.
2. **Einheitliche `overhead_v1`-Artefaktmaskierung:**
   - **Roboterpose-Auswertung** nur auf Schritten `t` mit `gt_valid[t] == True` und `|gt_dt_ms[t]| <= 60.0`.
   - **Dosen-Auswertung** je Dose `k ∈ {0..3}` nur auf Schritten `t` mit `gt_cans_valid[t, k] == True` (schließt `NaN` unter dem Roboter/Schieber aus) **und** `t < GT_BAD_FROM.get((episode_stem, k), ∞)` für dokumentierte Deckenkamera-Farbsprünge (u. a. `live_fsm_live_task2_1797451140`, `k=3` ab `t=16`).
3. **Pflicht-Kennzahlen (jeweils gesamt sowie getrennt nach Phase `capture` / `home` und `in_view` vs. `out_of_view <= 15` Schritte):**
   - `pose_err_cm_median`, `pose_err_cm_p90`, `yaw_err_deg_median`, `yaw_err_deg_p90`, `pose_valid_share`, `pose_cov90` (Anteil wahrer Posen innerhalb des `90 %`-Ellipsoids von `cov_pose`).
   - `can_err_cm_median` & `can_err_cm_p90` (`in_view` und `remembered_out_of_view`), `can_recall` / `can_fpr` (`can_conf >= 0.5` auf Tisch) sowie `can_cov90` (`cov_cans_body`).


