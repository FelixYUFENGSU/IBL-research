# IBL: mouse breathing sensor fusion

Fusing thermistor, airflow, and LFP signals to study breathing rhythm and sensor agreement in mouse recordings.

## Setup

See [docs/setup.md](docs/setup.md).

## Layout

- `data/` — raw/processed session data (not synced to source control)
- `docs/` — setup notes and research notes ([docs/notes.md](docs/notes.md))
- `results/` — generated figures and tables (not synced to source control)
- `scripts/thermistorTruth/` — thermistor-as-reference notebooks and standalone scripts
- `src/ibl/` — reusable Python modules
- `tests/` — tests for `src/ibl`
