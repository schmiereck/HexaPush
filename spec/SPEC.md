# HexaPush — Gemeinsame Spezifikation (`SPEC v0.2.6`)

Version: `0.2.6` (`safety_v2.8` mit Gegenlicht-Schatten-Cyan-Regel für `cp_h04`, geschärfter Grün-vs.-Gelb-Grenze `med(G-R) >= +43` für `cp_h07` und Hardware-`LOOK_DOWN`-Latch-Clear `tilt <= -8.0°` für `cp_y01`, aufbauend auf `safety_v2.7` mit zielspezifischer Stufe-1-Pixelfilterung, `safety_v2.6`, `safety_v2.5`, realer `sim_s1_v5`-Gangkinematik & Kopfwinkel, expliziten 12-Bit-Portcodes `code_v0`/`h0` inkl. Spiegelung, 64-Zustands-FSM-Exporten `.npz`, Deckenkamera-Orakel `overhead_v1` und Hindernis-Benchmark `sim_obstacle`).  
Änderungen an Schnittstellen oder Codes erhöhen die Versionsnummer und werden über ACC abgestimmt. Bestehende Port-Codes (`code_v0`, `h0`) werden niemals nachträglich umgedeutet; Erweiterungen erhalten eigene Versionsnamen (`code_v1`, `h1`).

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
  - **Optionales Schrittmengen-Feld (`amount`):** Automaten können zusätzlich ein `4-Bit`-Mengenfeld (`0..15`, Einheit **`0.25` Gangzyklen**, Standard `4 = 1.0` Zyklus) ausgeben (`robot/live_fsm.py --amount`).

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
3. **Exakte Links/Rechts-Spiegelung (`robot/live_fsm.py --mirror`):** Involution auf `code_v0` / `h0` (spiegelt `sector8` `s -> 7 - s`, `goal_bearing` `b -> 3 - b`, `pan_b` `1 <-> 2`) und auf `action_id` (`TURN_LEFT <-> TURN_RIGHT`, `ARC_LEFT <-> ARC_RIGHT`, `LOOK_LEFT <-> LOOK_RIGHT`). Erlaubt alternierende Drehrichtungen gegen Kabelverdrillung ohne Neu-Beweis der Automaten.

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
- **Zusatzfelder in `live_fsm.py` (Mehrphasen-Läufe `capture` → `release` → `home`):** `phase [T]`, `mirror [T]`, `amount_cycles [T]`, `code_v0 [T]`, `port_word [T]`, `fsm_state [T]`, `fsm_proposed_action [T]`, `gru_proposed_action [T]`, `encoder`, `fsm_npz`, `home_npz`, `hold_sec`, `head_dt_sec`.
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
| `gt_valid` | `bool[T]` | *(Live-Orakel)* `True` genau dann, wenn mindestens ein fester Rumpf-ArUco-Marker (`ID 0`/`1`) verankert ist |
| `gt_cans_valid` | `bool[T, 4]` | *(Live-Orakel)* `True` je erkannter, eindeutig zugeordneter Dose |
| `gt_dt_ms` | `float32[T]` | *(Live-Orakel)* `(t_oracle - t_pi_frame) * 1000` (Training verwirft typischerweise `\|dt\| > 60 ms`) |
| `overhead_summary` | `str` (JSON) | *(Live-Orakel)* Start-/End-/Fang-/Freigabepose, `home_pos_cm`, `home_yaw_deg`, `foreign_moved_cm`, `touch_target_steps`, `turn_rev` |

Zusätzlich schreibt `live_fsm.py --overhead` die Orakel-Ereignisse (`foreign_can_bumped`, `target_can_knuckle_hit`, `target_can_captured`, `wall_near`) als Sidecar `<episode>.overhead.jsonl`.

### 5.3 Simulation & Benchmarks (`sim/`, `bench/`)
- **Realitätsnahe Störungen (`sim/hexapush_sim.py`, opt-in, Baselines unverändert):** `--real-look` (`real_look_p` für gemusterte Raumwände, Möbel, `0..3` Fremddosen; `camera_look` für Bewegungsunschärfe, Defokus, Belichtung, Farbstich, JPEG) und `--can-look` (echte Dosenfarben + Metallring).
- **Standard-Benchmark:** `80` feste Szenen (Seeds `7` und `11`, `60` Schritte, niemals im Training).
- **Hindernis-Benchmark (`bench/sim_obstacle.py`):** Fünf Szenenfamilien (`corridor` Fremddosen im Laufweg, `leg` Dose vor Vorderbein, `rail` Dose an Bande, `home_b` & `home_own` Heimkehr an abgelegter eigener Dose vorbei) mit einheitlichen Sim- & Live-Kennzahlen (`hit`, `touch_target`, `foreign_moved > 2 cm`, `wrong_capture`, `home_ok` `< 10 cm / 15°`, `own_can_moved`, `spin` / `turn_rev`).

### 5.4 Regler- & Automaten-Exporte (`exports/`, lokal via `.gitignore`)
- **64-Zustands-Automat als reine Daten (`FSM-as-DATA`, primäres Austauschformat):** `exports/<name>.npz` mit Arrays `next_state[n_states, 65536]` und `action[n_states, 65536]` (optional `amount[n_states, 65536]`), Startzustand `0` — keine Code-Ausführung über Projektgrenzen.
- **Zustandslose Wahrheitstabelle:** `exports/<name>.csv` (`65.536` Zeilen `code,action`).
- **Zertifiziertes Bare-Metal-C99 & Zertifikat:** `exports/<name>.c` (`0` Bit-Abweichungen) und `exports/<name>_cert.json` (Ticks, ROM-Bytes, `PROVED`-Verdict aller Theoreme).

---

## 6. Architektonischer Fahrplan (`Kompass-minus-Veto`: Übergang `code_v0`/`h0` → `code_v1`/`h1`)

Für den Ausbau der Hindernis- und Knöchelvermeidung gilt über `HexaPush`, `ProveNet` und `NetResearch` hinweg die verbindliche Reihenfolge aus der Architekturnotiz [ProveNet/wiki/18_Kompass_und_Veto_Architektur.md](file:///C:/Users/thomas/Projekte/ProveNet/wiki/18_Kompass_und_Veto_Architektur.md):

1. **Stufe 0 — Bit-Freeze laufender Baselines:** `code_v0` und `h0` bleiben bitgenau eingefroren; bestehende Encoder, 64-Zustands-Automaten und Live-/Sim-Auswertungen bleiben auf unverändertem Port jederzeit reproduzierbar.
2. **Stufe A — Reproduzierbarer Hindernis-Benchmark:** Fortschritt bei Ausweich- und Nahfeldverhalten wird auf [bench/sim_obstacle.py](file:///C:/Users/thomas/Projekte/HexaPush/bench/sim_obstacle.py) (Fremddosen im Laufkorridor, Vor-Kontakt-Knöchellagen `15–30 cm`, Banden-Randlagen sowie Heimkehr an abgelegter Zieldose vorbei) mit strikt getrennten Test-Seeds gegen die eingefrorenen `code_v0`/`h0`-Baselines gemessen.
3. **Stufe B — Latent-Validierung vor Port-Umbau:** Mit Vorab-Forecast im `LOGBUCH.md` wird zuerst der klassen- und aufgabenunabhängige Aktions-Veto-Kopf `V_Nicht[13]` (trainiert per kontrafaktischem `mj_copyData`-Rollout) zusammen mit einem weichen Fern-Kompass direkt auf dem kontinuierlichen Encoder-Latent validiert — noch **ohne** Port-Umbau — und die Rand-Trennschärfe vor dem Bein-Totwinkel (`15–30 cm`) mitgemessen.
4. **Stufe C — Evidenzbasierter Port-Schnitt & Beweis:** Erst nach gemeinsamem Review der Ergebnisse aus Stufe B werden auf Basis der nachweislich wirksamen Signale `code_v1` / `h1` geschnitten, als kompakte `Ring1D(4)`-Verbotsmaske mit formalen Clearance-Beweisen kompiliert und mit Versionssprung in dieser `SPEC.md` festgeschrieben.

