# `robot/` — Adeept RaspClaws Hardware-Anbindung & S0-Runner

Eigentümer: **ProveNet**

Enthält ausschließlich Hardware-nahe Integration für den echten Adeept RaspClaws Hexapod:
- Verbindung zu `src.raspclaws_client.RaspClaws` (`TCP 10223` + `ZMQ 5555`)
- S0-Teleop, Fovea-/Peripherie-Livevorschau & Episoden-Logger gemäß [`spec/SPEC.md`](../spec/SPEC.md)
- Live-Runner für verifizierte C99-/CSV-Regler auf dem Tisch
