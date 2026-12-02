# HexaPush — Gemeinsame Spezifikation (`SPEC v0.1.0`)

Version: `0.1.0` (verbindlicher Vertrag zwischen `sim/`, `robot/`, `netresearch/` und `provenet/`).
Änderungen an Schnittstellen oder Codes erhöhen die Versionsnummer und werden über ACC abgestimmt.

---

## 1. Arena & Physische Spielmaße

- **Tisch:** ca. `1.50 m × 0.80 m` (`X ∈ [-0.75, +0.75] m`, `Y ∈ [-0.40, +0.40] m`), glatte Oberfläche mit umlaufenden Banden (Höhe mind. `0.06–0.08 m`).
- **Dosen (4 Zielobjekte):** Zylinder, Höhe `0.11 m` (`11 cm`), Durchmesser `0.075 m` (`7,5 cm`), stehend auf dem Tisch:
  - `can_id = 0`: **rot** (`red`)
  - `can_id = 1`: **grün** (`green`)
  - `can_id = 2`: **blau** (`blue`)
  - `can_id = 3`: **gelb** (`yellow`)
- **Störobjekte:** Beliebige Haushalts-/Laborobjekte auf dem Tisch, die in Farbe/Form von Ziel-Dosen und Toren getrennt werden müssen (Verdeckung und Umfahren explizit möglich).
- **Tore (2 Stück, gegenüberliegende schmale `0.80 m`-Tischseiten):** ca. DIN A5 quer (`0.21 m × 0.15 m`):
  - `goal_id = 0` (**Tor A**, z. B. `X = -0.75 m`): Hochkontrastiges **`2×3`-Schwarz-Weiß-Schachbrett** (Feldgröße ca. `7 × 7,5 cm`; optional schmaler Cyan-Rahmen).
  - `goal_id = 1` (**Tor B**, z. B. `X = +0.75 m`): Hochkontrastige **konzentrische Schwarz-Weiß-Zielscheibe** oder **fettes schwarzes „X“** auf weißem Grund (optional schmaler Magenta-Rahmen).
  - *Begründung:* Grundfarben Rot/Grün/Blau/Gelb sind für die Dosen reserviert; grobe S/W-Geometrie bleibt in `48×48`/`16×16` auch über `1.50 m`, bei schwankendem Licht und bei Teilverdeckung durch eine Dose eindeutig.
- **Schieber am Adeept RaspClaws:** Zwei vordere Federdrähte in Trichterform:
  - Öffnung vorne ca. `0.10–0.11 m`, nach hinten verjüngt auf ca. `0.08–0.085 m`, Tiefe `0.06–0.08 m` vor den vorderen Beinspitzen, Höhe `0.025–0.04 m` über der Tischoberfläche.
  - Ermöglicht „in die Zange nehmen“ und Drehen, um Dosen von der Bande und aus den Ecken zu lösen.
- **Aufgabe (`task_id`):** `(target_can_id ∈ {0,1,2,3}, target_goal_id ∈ {0,1})` → `8` Aufgaben (`task_id = target_can_id * 2 + target_goal_id`).

---

## 2. Kamera & Retina (`retina_v1`)

Beide Seiten (`sim/` und `robot/`) liefern pro Regelungsschritt exakt denselben Eingabe-Tensor aus dem `640×480` RGB/BGR-Kamerabild (`5–10 Hz` Live-Zielrate):

| Feld | Typ & Form | Beschreibung |
| :--- | :--- | :--- |
| `fovea_rgb` | `uint8[3, 48, 48]` | Gewölbt abgetastetes Fovea-Bild (dicht im Zentrum, quadratisch gestaucht am Rand) um das Blickzentrum (`320, 240` bzw. Fixationspunkt) |
| `periph_rgb` | `uint8[3, 16, 16]` | Globales Vollbild-Downsampling (Flächenmittel über das gesamte `640×480`-Sichtfeld) |
| `head_pan_deg` | `float32` | Aktueller Kopf-Schwenkwinkel in Grad (`-60..+60`, `0` = geradeaus) |
| `head_tilt_deg` | `float32` | Aktueller Kopf-Neigewinkel in Grad (`-45..+30`, negativ = nach unten Richtung Schieber) |
| `task_id` | `uint8` | Gewünschter Auftrag `0..7` `(target_can_id, target_goal_id)` |

---

## 3. Diskreter Aktionsraum (`actions_v1`)

Kompatibel sowohl zur MuJoCo-Simulation als auch zu den TCP-Befehlen von `RaspClaws`:

| `action_id` | Name | RaspClaws TCP-Mapping | Bedeutung |
| :---: | :--- | :--- | :--- |
| `0` | `STOP` | `DS` + `TS` | Anhalten / Stillstand |
| `1` | `FORWARD` | `forward` | Geradeaus vorwärts schieben/laufen |
| `2` | `BACKWARD` | `backward` | Rückwärts ausparken / vom Rand lösen |
| `3` | `TURN_LEFT` | `left` | Auf der Stelle links drehen (auch zum Zange-Ausrichten) |
| `4` | `TURN_RIGHT` | `right` | Auf der Stelle rechts drehen |
| `5` | `ARC_LEFT` | `forwardLeftArc` | Vorwärts-Linksbogen (Feinanfahrt / Mitführen) |
| `6` | `ARC_RIGHT` | `forwardRightArc` | Vorwärts-Rechtsbogen |
| `7` | `STRAFE_LEFT` | `strafeLeft` | Seitwärts links (Ausrichten / Bande lösen) |
| `8` | `STRAFE_RIGHT` | `strafeRight` | Seitwärts rechts |
| `9` | `LOOK_LEFT` | `lookLeft` | Kopf nach links schwenken (Umfeld-/Torsuche) |
| `10` | `LOOK_RIGHT` | `lookRight` | Kopf nach rechts schwenken |
| `11` | `LOOK_DOWN` | `lookDown` | Kopf nach unten neigen (Nahbereich im Schieber) |
| `12` | `LOOK_HOME` | `lookHome` | Kopf in Grundstellung |

---

## 4. Dual-Port Latent-Schnittstelle (`latent_port_v1`)

1. **Kontinuierlicher Latent (in `netresearch/`):** Objekt-Slots (`Ziel-Dose`, `Ziel-Tor`, `Störobjekt/Verdeckung`, `Bande/Ecke`), Weltmodell, Wertfunktion, Tag/Nacht-Konsolidierung.
2. **Diskreter 16-Bit-Port (`uint16` Code `0..65535` → ProveNet Regler / Schild):**

| Bitbereich | Typ | Eigentümer | Belegung |
| :--- | :--- | :--- | :--- |
| `Bits 0..11` | **Freie Entscheidungsbits** (`12 Bit`) | NetResearch (gelernt, wie `K2`) | Durch End-to-End-/Wert-Planung belegte diskrete Repräsentation (Zielrichtung, Größe/Abstand, Verdeckung, Torsicht, Zangenphase) |
| `Bit 12` | **Festes Sicherheitsbit** | Eindeutiger Sicherheitsdetektor | `wall_near` (`1` = Tischbande kritisch nah vor Roboter) |
| `Bit 13` | **Festes Sicherheitsbit** | Eindeutiger Sicherheitsdetektor | `camera_stale` (`1` = Kamerabild veraltet/verloren) |
| `Bit 14` | **Festes Sicherheitsbit** | Eindeutiger Sicherheitsdetektor | `can_in_pusher` (`1` = Dose sicher im Zangen-Nahbereich erkannt) |
| `Bit 15` | **Festes Sicherheitsbit** | Eindeutiger Sicherheitsdetektor | `servo_or_tilt_limit` (`1` = Kopf-/Servo-Limit erreicht) |

**Formale ProveNet-Sicherheitsinvarianten (über alle `65.536` Codes formal bewiesen):**
- `valid_action_range`: Ausgabeaktion immer in `0..12`.
- `camera_stale_stop`: Wenn `Bit 13 == 1` (`camera_stale`), muss `action == 0` (`STOP`).
- `wall_near_guard`: Wenn `Bit 12 == 1` (`wall_near`) und nicht in definierter Dreh-/Rückwärts-Auslösung (`FORWARD` / `ARC_*` verboten, sobald `Bit 12 == 1` und `Bit 14 == 0` bzw. explizite Rückzugsregel), darf kein ungebremstes Vorwärtsschieben in die Bande ausgelöst werden.
- `servo_limit_guard`: Wenn `Bit 15 == 1`, dürfen keine weiteren Kopf-Schwenks in Richtung Anschlag emittiert werden.

---

## 5. Daten- & Export-Schemata

### 5.1 Episoden-Daten (`data/episodes/`)
Pro Episode eine `.npz`-Datei + Eintrag in `data/episodes/episodes_index.csv`:
- `fovea_rgb`: `uint8[T, 3, 48, 48]`
- `periph_rgb`: `uint8[T, 3, 16, 16]`
- `head_pan_deg`: `float32[T]`
- `head_tilt_deg`: `float32[T]`
- `task_id`: `uint8[T]`
- `action_id`: `uint8[T]`
- `safety_bits`: `uint8[T]` (`Bit 0..3` entsprechen `Bits 12..15`)
- `timestamp_sec`: `float64[T]`
- `source`: `"real_teleop"` | `"real_s0"` | `"sim_mujoco"` | `"real_live"`
- `reward_or_done` (optional in Sim/Ende): `float32[T]` / `bool[T]`

### 5.2 Regler-/Policy-Exporte (`exports/`)
- Wahrheitstabelle: `exports/<model_name>.csv` (`65.536` Zeilen, Header `code,action` für `code = 0..65535`).
- Zertifiziertes C99: `exports/<model_name>.c` (0/65.536 Abweichungen ggü. CSV & ProveNet-Genom).
- Beweiszertifikat: `exports/<model_name>_cert.json` (Knotenzahl, ROM-Bytes, `PROVED`-Status aller Invarianten).
