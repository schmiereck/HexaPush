# HexaPush — Aktueller Stand, Architektur-Leitplanken & Fahrplan

**Stand:** 2026-12-30 (`HexaPush 57b24cc`, `ProveNet wiki/20 §13.33` & `wiki/21`, `NetResearch 7a72cc3`)  
**Architektin & Reviewerin:** `antigravity` (verbindliche Langfassung in `ProveNet/wiki/20_Roboter_Sprache_und_Auftragsebene.md` und Forschungs-Ausblick in `ProveNet/wiki/21_Offene_Objektkarte_JEPA_und_Doppelspur.md`).

---

## 1. Erreichte Basis (Sim & Live)

- **Aktuelles Standard-Profil: `robot_v5` (`HexaPush 7d06ae8`, live & im Sim bestätigt):**
  - **Wahrnehmung:** `v18c@1` (Position/Sicht) + `b1@0` (Richtungskopf inkl. `1,27×`-Faktor mit Dose im Schieber) + **`evC@0`** (gleichmäßige `48×48`-Retina, live auf `vd17` nach allen 5 Kriterien bestätigt: Gelb `77,5 %`, Grün `92,5 %`, Blau `97,0 %`, `0/14` Fehlgriffe).
  - **Fahren (Doppelspur `TwoNets`, `robot/planner/avoid_net.py`):** `ppo_e6_s0` (`obs_v1`, 36 Werte) als bewährtes Grundnetz + **`t2_r2` (`AvoidNet`, `obs_v2`, 46 Werte)** nahe markierter `avoid`-Dosen mit automatischem Rückfall auf `ppo_e6_s0` (`10` ohne Fortschritt / `40` Schritte) gemäß „lieber abliefern“. Im Pixel-Simulator mit und ohne Gyro bestanden (`§13.28`) und live in `vd18` bestätigt (`§13.30`).
  - **Pose & Sichtbarkeit:** `GyroPose` (`goal_vis_min = 0,9`, `beside_fails_m = 0,105`) + **`TurnVO` (`2a`)** als live angenommene visuelle Drehung (`0,5°` Median gegen Gyro in `vd17`, `--home-e3a vo`). Passive 2D-Karten-Visualisierung (`robot/map_view.py`, `57b24cc`) im Live-HUD (`live_fsm.py`) und in `sim_view.py`.
  - **Sicherheit:** `E0` (`safety_v2.8`, formal bewiesen) bleibt unverändert aktiv.
- **Sprach- und Auftragsschicht (`robot/language/`, `CommandStack`, `CommandLink`):**
  - Mit lokalem `qwen3:4b-instruct` im Trockentest (`12/16` mit `asked`-Formular, stille Falschausführungen `5 → 1`) und im Simulator hinter `/status` + `/command` validiert (`§13.4`, `§13.6`). Choice-/Logit-API als Merkposten in `§13.7`.
- **Schritt B „Blick nach unten (`−9,93°`)“ für liegende Dosen (`NetResearch 7a72cc3`):**
  - Live am stehenden Roboter bestanden (`6/12` liegend vs. `0/12` gerade, `4/4` stehend, `0/17` falsche Farbe) → **Schritt C** (kleine bestätigende Kopf-Aktion im Simulator) freigegeben.

---

## 2. Fünf verbindliche Architektur-Leitplanken (2026-12-26) [E]

1. **Kamera zuerst, Gyro als Fusion (kein Ersatz):** Visuelle Eigenbewegung (`Δyaw` + Stillstand aus `frame[t-1] → frame[t]` über raum-unabhängigen Bildversatz / optischen Fluss an Hintergrund, Banden und Dosen — kein Hintergrund-Auswendiglernen) wird eine explizite Komponente. Jede Orientierungs-Abnahme wird **mit und ohne Gyro** gemessen. **Pflichtregel:** Alle neuen Live-Läufe immer mit `--raw-dir`.
2. **Kein Decken-Babysitting (Balance LLM vs. Roboter):** Das LLM plant Aufgaben und sendet nur große Sprachbefehle (`GRAB`, `TRANSPORT`, `RELEASE`, `GO`, `FACE`, `ORIENT`). Festfahren, Stillstand und Selbst-Orientierung liegen **im Roboter**. Haupt-Abnahmemaß ist immer **„am Tor ohne Hilfe / ohne Decken-`pose`“**; die Deckenkamera ist Messgerät, nicht Dauer-GPS.
3. **Schalter-Stopp & Konsolidierung:** Keine neuen dauerhaften „Standard-aus“-Schalter ohne Architektur-Review. Experiment-Schalter werden zeitnah entweder ins eine Standard-Profil übernommen oder wieder entfernt.
4. **Stufe 4 (`obs_v2`) vor neuen Skript-Pflastern:** Fremddosen-Ausweichen, `avoid`, Banden-Befreiung (`rail_live`) und beliebige Zielpunkte (Ecken, neben Dosen) werden im **RL-Skill gelernt**, nicht als neue Sonderregeln in `CommandStack` nachgebaut. **`obs_v2` bleibt retina-unabhängig** (nur metrische/semantische Eingaben).
5. **Echter Klein-LLM-Test:** Die Sprachschnittstelle wird früh mit einem **echten kleinen LLM** (nicht nur Claude) gegen `robot/language` geprüft, bevor Stufe 5/6 zementiert wird.

---

## 3. Rollen & Fahrplan (Schritte 0–5)

- **Architektin & Reviewerin (`antigravity`):** Leitplanken, Review vor neuen Verträgen/Schaltern/Stufenübergängen.
- **HighLevel:** Sprach-, Ausführer- und Stack-Ebene (`robot/language/`, `CommandStack`, Konsolidierung, interner `stuck`-Melder).
- **NetResearch:** Wahrnehmung, Trainings & wissenschaftliche Abnahmen (`res_v1`, visuelle Eigenbewegung, `obs_v2`-RL).
- **ProveNet:** Hardware, Live-Tests & Deckenkamera-Oracle (Live nur nach Thomas' Go; „ohne Hilfe“ vs. „mit Hilfe“ getrennt berichten).

| Schritt | Ziel |
|---|---|
| **0. Festzurren** ✅ | Leitplanken, Rollen & Fahrplan in `ProveNet/wiki/20` + `HexaPush/STAND.md` + ACC-Abstimmung |
| **1. `res_v1` (`evC@0`)** ✅ | `48×48` gleichmäßig (`u48`); `evC@0` live auf `vd17` nach allen 5 Bedingungen bestätigt (`Gelb 77,5 %`, `0/14` Fehlgriffe) |
| **2. Visuelle Eigenbewegung (`VO`)** ✅ | `TurnVO` (`2a`) live angenommen (`0,5°` Median gegen Gyro in `vd17`); kurzer Live-Check ohne Gyro (`--home-e3a vo`) folgt nach Servo-Tausch |
| **3. Konsolidierung & Autonomie** ✅ | Standard-Profil `robot_v5` (`7d06ae8`), Altcode entfernt, passive Map-Visualisierung (`57b24cc`), Schritt B Blick nach unten bestanden → Schritt C im Sim |
| **4. Stufe 4 (`obs_v2`-RL)** | `TwoNets` (`ppo_e6_s0 + t2_r2`) im Sim (mit/ohne Gyro) & live (`vd18`) bestanden; Backlog fürs spätere Grundnetz: freie Ziele, verdeckte Zieldose, zweite Dose im Tor |
| **5. Klein-LLM-Test & Live ohne Hilfe** | Trockentest & Sim-Test mit `qwen3:4b` + `asked`-Formular erledigt; nächster Meilenstein: Live über `/command` + `/status` ohne Decken-Hilfe (API-Modell oder Choice-/Logit-API) |
| **6. Ausblick: Doppelspur, 16-Objekt-Karte & Aktions-JEPA** `[I]` | Stabile Basis-Spur A immer parallel zu lernender/experimenteller Spur B; generischer `16`-Objekt-Vektor `(obj, dx, dy, radius, z)` für unbekannte Hindernisse & Aktions-JEPA im Wach-/Schlaf-Zyklus (`ProveNet/wiki/21`) |
