# `provenet/` — Dünner ProveNet-Adapter

Eigentümer: **ProveNet** (eigenes `.venv`, ruft das `ProveNet`-Kernpaket als Abhängigkeit auf — kein doppelter Kerncode).

Verantwortlich für:
- Größenbeschränkte Policy-/Bit-Tree-Synthese (`K2`-Stil) auf dem `latent_port_v1`-Codeport
- Formale Beweise über alle `65.536` Codes (insbesondere Sicherheitsinvarianten auf `Bits 12..15`)
- CEGIS-Nachbesserung bei Hardware-/Sim-Fehlern und Bare-Metal C99-Export nach `exports/`
