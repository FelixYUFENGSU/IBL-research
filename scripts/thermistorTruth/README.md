# thermistorTruth

Thermistor-as-reference analyses from Oct–Nov 2026: sensor inventory, agreement / PLV
across sessions, breath-rate detection, and the meeting plots. Run from the repo root,
e.g. `uv run python scripts/thermistorTruth/inventory.py`.

| File | What it does → output |
|---|---|
| `inventory.py` | Checks metadata vs. actual respiratory signals for all 33 sessions → `results/inventory_all.csv` |
| `agreement.py` | Band-pass + Hilbert phase, windowed PLV per sensor pair across sessions, with shifted-signal chance level → `results/agreement_sessions.csv` |
| `agreement_marimo.py` | Notebook view of the agreement results (reads the CSV; no heavy compute) |
| `agreement_rate_marimo.py` | Empty placeholder |
| `breathing_rate_marimo.py` | Notebook: counts individual breaths per sensor, rates per session, sensitivity checks → `results/breathing_rate/*.csv` |
| `breathingPause.py` | Notebook: breathing-pause / signal-drop detector with justification plots (reads `results/drop_events/`) |
| `run_drop_events.py` | Runs the drop detector on every session → `results/drop_events/{drop_events.csv, summary.json}` |
| `export_clips.py` | Renders MP4 clips (video + traces) for drop events → `results/clips/` |
| `export_viewer_chunks.py` | Per-event 250 Hz JSON chunks + video symlinks for the viewer → `results/viewer_chunks/`, `viewer/video/` |
| `m1Session.py` | Runs the PipelineStruct sections 3–10 on every M1 session → `results/m1Session/<session>/` (figures, `summary.json`), `across_sessions.png` |
| `m1Session_marimo.py` | Notebook view of the per-session M1 results (imports `m1Session`) |
| `PipelineStruct_marimo.py` | Original single-session pipeline notebook (overview, spectra, PLV, filter-band sweep) |
| `meeting_plots.py` | Two screen-share figures for the PI meeting, read from `results/` → `results/figures/` |
| `test.py` | Scratch marimo notebook |
