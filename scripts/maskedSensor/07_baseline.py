"""No-ML baseline: predict a masked sensor's phase from the other two sensors.

Idea (plain words): when breathing is clean, all sensors turn together but with a roughly fixed
offset (e.g. thermistor is usually X degrees ahead of airflow). So: learn that typical offset
on the TRAIN recordings, then predict the hidden sensor by taking each visible sensor's phase,
shifting it by the offset, and averaging the results as arrows (unit vectors) on a circle.
Scored on the TEST recordings.

Outputs: results/masked_model/baseline_results.csv   (scores by target, trust filter, recording, per-sample noise type)
         results/masked_model/exclusion_breakdown.csv (why samples are not scored)
Run from the repo root:  uv run python scripts/maskedSensor/07_baseline.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ibl.baseline import learn_offsets, predict_phase

ROOT = Path(__file__).resolve().parents[2]
PROC, RES = ROOT / "processed", ROOT / "results" / "masked_model"
SENSORS = ["thermistor", "airflow", "lfp"]
N_CHANCE = 20                                     # random pairings averaged for the chance level
rng = np.random.default_rng(0)

# ---------- 1. Learn phase offsets on TRAIN only (circular mean of target - source) ----------
splits = json.load(open(PROC / "splits.json"))
offset = learn_offsets(PROC, splits["train"])                                 # offset[s, t]: add to source s to predict t
print("learned offsets (degrees), rows = source, cols = target:")
print(pd.DataFrame(np.degrees(offset).round(1), index=SENSORS, columns=SENSORS).to_string())

# ---------- 2. Predict on TEST windows ----------
w = np.load(PROC / "windows_test.npz")
# Use windows that start every 4 s so they tile the recordings with no overlap
# (the 1-s step windows repeat the same samples 4 times, which would just reweight the scores).
keep = (w["start_s"] % 4 == 0)
g = lambda k: w[k][keep]
z = g("cos").astype(np.float64) + 1j * g("sin").astype(np.float64)            # (nw, 400, 3)
quality, pause, missing = g("quality"), g("pause"), g("missing")
conf5, conf1 = g("target_conf"), g("target_conf_1s")
rec_names = w["recordings"][g("rec_id")]
nw = len(z)

# Per-SAMPLE noise types (see ibl.preprocess.sample_noise_types): 0 calm, 1 near_pause, 2 artifact.
# They differ per target sensor (artifact = a sensor we would predict FROM has bad quality).
noise = g("noise_type")                                                       # (nw, 400, 3)
NOISE = {"calm": 0, "near_pause": 1, "artifact": 2}

# Which "can I trust the thermistor phase here?" map to apply to the thermistor target.
trust = {"conf5s": conf5, "conf1s": conf1, "none": np.ones_like(conf5)}


def score(pred, true, mask):
    """Median absolute phase error (degrees) and PLV between prediction and truth."""
    if mask.sum() == 0:
        return np.nan, np.nan, 0
    err = np.angle(np.exp(1j * (pred[mask] - true[mask])))                    # wrapped to -pi..pi
    return np.degrees(np.median(np.abs(err))), np.abs(np.mean(np.exp(1j * err))), int(mask.sum())


rows, excl_rows = [], []
for t, target in enumerate(SENSORS):
    # Prediction: each OTHER sensor that is available and has OK quality at that sample votes with its
    # phase shifted by the learned offset; votes are averaged as arrows (see ibl.baseline).
    pred, n_votes = predict_phase(offset, z, quality, missing, t)
    true = np.angle(z[:, :, t])

    # ---- exclusion breakdown: why is a sample NOT scored? Reasons are checked in this order and each
    # sample is counted under the FIRST reason that applies, so the percentages add up.
    reasons = [("target sensor missing", missing[:, t][:, None] & np.ones_like(pause)),
               ("target quality bad", ~quality[:, :, t]),
               ("in a pause", pause),
               ("no source usable", n_votes == 0)]
    for rname in ["ALL"] + sorted(set(rec_names)):
        rsel = np.ones(nw, bool) if rname == "ALL" else rec_names == rname
        left = np.ones((rsel.sum(),) + pause.shape[1:], bool)                 # samples not yet excluded
        total = left.size
        row = {"target": target, "recording": rname, "n_samples": total}
        for label, m in reasons:
            hit = left & m[rsel]
            row[f"excluded: {label} (%)"] = round(100 * hit.sum() / total, 1)
            left &= ~hit
        row["scored, no trust map (%)"] = round(100 * left.sum() / total, 1)
        if t == 0:   # the two thermistor trust maps, each applied on top of the reasons above
            row["scored with target_conf 5 s (%)"] = round(100 * (left & conf5[rsel]).sum() / total, 1)
            row["scored with target_conf_1s (%)"] = round(100 * (left & conf1[rsel]).sum() / total, 1)
        excl_rows.append(row)

    # ---- scores
    base = quality[:, :, t] & ~pause & (n_votes > 0) & ~missing[:, t][:, None]
    for tname, tmap in (trust.items() if t == 0 else [("none", trust["none"])]):
        scorable = base & tmap
        for rname in ["ALL"] + sorted(set(rec_names)):
            sel = np.ones(nw, bool) if rname == "ALL" else rec_names == rname
            idx = np.where(sel)[0]
            for gname in ["all"] + list(NOISE):
                gm = np.ones_like(scorable[idx]) if gname == "all" else (noise[idx, :, t] == NOISE[gname])
                m = scorable[idx] & gm
                err_deg, plv, n = score(pred[idx], true[idx], m)
                if n == 0:
                    continue
                # Chance: pair each window's prediction with the true phase of a DIFFERENT random test
                # window (same positions); both windows' target samples must be scorable.
                ch = []
                for _ in range(N_CHANCE):
                    other = (idx + rng.integers(1, nw)) % nw                  # shift by a random non-zero amount
                    ch.append(score(pred[idx], true[other], m & scorable[other])[:2])
                ch = np.nanmean(np.array(ch), axis=0)
                rows.append({"target": target, "target_filter": tname, "recording": rname, "noise_type": gname,
                             "n_samples": n, "median_abs_err_deg": round(err_deg, 1),
                             "plv": round(plv, 3), "chance_median_abs_err_deg": round(ch[0], 1), "chance_plv": round(ch[1], 3)})

df, ex = pd.DataFrame(rows), pd.DataFrame(excl_rows)
df.to_csv(RES / "baseline_results.csv", index=False)
ex.to_csv(RES / "exclusion_breakdown.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print("\n=== exclusion breakdown (% of all test samples) ===")
print(ex.to_string(index=False))
print("\n=== scores, all test recordings pooled ===")
print(df[df.recording == "ALL"].drop(columns="recording").to_string(index=False))
print("\n=== scores per test recording (thermistor: conf1s) ===")
print(df[(df.recording != "ALL") & (df.target_filter.isin(["conf1s", "none"]) | (df.target != "thermistor")) & (df.target_filter != "none") | ((df.recording != "ALL") & (df.target != "thermistor"))].to_string(index=False))
