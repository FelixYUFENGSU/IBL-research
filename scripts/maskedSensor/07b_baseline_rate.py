"""Stronger non-ML baseline: the phase offset between sensors depends on the local breathing rate.

Like 07, but instead of ONE offset per (source, target) pair, there is one offset per breathing-rate bin.
On TRAIN, the local rate comes from the SOURCE sensor's phase speed (unwrapped phase slope over 2 s),
rates are binned (<2, 2-3, 3-4, 4-6, >6 Hz) and the circular-mean offset is computed per bin. At prediction,
each source's offset is picked by its current rate bin.

Why: this tests whether a CHANGING LAG explains most of what a learned model could gain
(Rafilson 2025: the LFP delay depends on breathing rate). If this barely beats the fixed offset, a model
has to gain from something else (waveform shape, combining sensors cleverly, ...).

Scored exactly like 07 (ibl.evaluate.evaluate_test) and with ibl.injection.evaluate_injection.
Outputs: results/masked_model/baseline_rate_results.csv, injection_rate.csv
Run from the repo root:  uv run python scripts/maskedSensor/07b_baseline_rate.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ibl.baseline import RATE_EDGES, learn_offsets_by_rate, make_rate_predict_fn
from ibl.evaluate import evaluate_test
from ibl.injection import evaluate_injection

ROOT = Path(__file__).resolve().parents[2]
PROC, RES = ROOT / "processed", ROOT / "results" / "masked_model"
SENSORS = ["thermistor", "airflow", "lfp"]

splits = json.load(open(PROC / "splits.json"))
offset_rate, count = learn_offsets_by_rate(PROC, splits["train"])             # offset[source, target, rate bin]
labels = [f"<{RATE_EDGES[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(RATE_EDGES[:-1], RATE_EDGES[1:])] + [f">{RATE_EDGES[-1]:g}"]
print("learned offsets (degrees) per SOURCE rate bin (Hz), and train samples per bin:")
for s in range(3):
    for t in range(3):
        if s != t:
            print(f"  {SENSORS[s]:10s} -> {SENSORS[t]:10s}: " + "  ".join(
                f"{lab}: {np.degrees(o):6.1f} (n={n // 1000}k)" for lab, o, n in zip(labels, offset_rate[s, t], count[s, t])))

predict_fn = make_rate_predict_fn(offset_rate)
df = evaluate_test(predict_fn)
df.to_csv(RES / "baseline_rate_results.csv", index=False)
inj = evaluate_injection(predict_fn)
inj.to_csv(RES / "injection_rate.csv", index=False)

pd.set_option("display.width", 250)
print("\n=== rate baseline, test (all test recordings pooled; thermistor with conf1s) ===")
print(df[(df.recording == "ALL") & (df.target_filter.isin(["conf1s", "none"]))].drop(columns=["recording", "n_samples"]).to_string(index=False))
