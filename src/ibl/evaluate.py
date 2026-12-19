"""Score any phase predictor on the TEST windows, the same way for every model.

`evaluate_test(predict_fn)` reproduces the scoring of scripts/maskedSensor/07_baseline.py: per target
sensor x thermistor trust filter x test recording x per-sample noise type, the median absolute phase error
(degrees) and the PLV between prediction and truth, plus a chance level (the prediction paired with the
true phase of a different random test window).

predict_fn(batch) -> predicted phase (radians), shape (B, 400); NaN = no prediction. `batch` is a dict
with x, cos, sin (B, 400, 3), quality (B, 400, 3) bool, missing (B, 3), target (B,). The TARGET sensor's
channel is hidden (zeros / quality False). Models must not look at anything else.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ["thermistor", "airflow", "lfp"]
NOISE = {"calm": 0, "near_pause": 1, "artifact": 2}          # per-sample noise types (see ibl.preprocess)


def test_arrays(path=None):
    """The non-overlapping (every 4 s) test windows and everything needed to score them."""
    w = np.load(path or ROOT / "processed" / "windows_test.npz")
    keep = w["start_s"] % 4 == 0
    g = lambda k: w[k][keep]
    return dict(x=g("x"), cos=g("cos"), sin=g("sin"), quality=g("quality"), pause=g("pause"), missing=g("missing"),
                conf5=g("target_conf"), conf1=g("target_conf_1s"), noise=g("noise_type"),
                rec_names=w["recordings"][g("rec_id")])


def hide_target(arrs, t):
    """Batch for target sensor t: copies of the inputs with channel t hidden (zeros / quality False)."""
    b = {k: arrs[k].copy() for k in ("x", "cos", "sin", "quality")}
    for k in ("x", "cos", "sin"):
        b[k][:, :, t] = 0
    b["quality"][:, :, t] = False
    b["missing"] = arrs["missing"]
    b["target"] = np.full(len(b["x"]), t, dtype=np.int64)
    return b


def score(pred, true, mask):
    """Median absolute phase error (degrees), PLV and sample count over the masked samples."""
    if mask.sum() == 0:
        return np.nan, np.nan, 0
    err = np.angle(np.exp(1j * (pred[mask] - true[mask])))
    return np.degrees(np.median(np.abs(err))), np.abs(np.mean(np.exp(1j * err))), int(mask.sum())


def evaluate_test(predict_fn, n_chance=20, seed=0, batch_size=1024):
    a = test_arrays()
    nw = len(a["x"])
    rng = np.random.default_rng(seed)
    trust = {"conf5s": a["conf5"], "conf1s": a["conf1"], "none": np.ones_like(a["conf5"])}
    rows = []
    for t, target in enumerate(SENSORS):
        full = hide_target(a, t)
        pred = np.concatenate([predict_fn({k: v[i:i + batch_size] for k, v in full.items()})
                               for i in range(0, nw, batch_size)])
        true = np.arctan2(a["sin"][:, :, t], a["cos"][:, :, t])
        # "At least one other sensor has OK quality" (same condition for every model, so scores are comparable).
        n_votes = sum(a["quality"][:, :, s] & ~a["missing"][:, s][:, None] for s in range(3) if s != t)
        base = a["quality"][:, :, t] & ~a["pause"] & (n_votes > 0) & ~a["missing"][:, t][:, None] & np.isfinite(pred)
        for tname, tmap in (trust.items() if t == 0 else [("none", trust["none"])]):
            scorable = base & tmap
            for rname in ["ALL"] + sorted(set(a["rec_names"])):
                sel = np.ones(nw, bool) if rname == "ALL" else a["rec_names"] == rname
                idx = np.where(sel)[0]
                for gname in ["all"] + list(NOISE):
                    gm = np.ones_like(scorable[idx]) if gname == "all" else (a["noise"][idx, :, t] == NOISE[gname])
                    m = scorable[idx] & gm
                    err_deg, plv, n = score(pred[idx], true[idx], m)
                    if n == 0:
                        continue
                    ch = []
                    for _ in range(n_chance):                       # chance: pair with ANOTHER window's true phase
                        other = (idx + rng.integers(1, nw)) % nw
                        ch.append(score(pred[idx], true[other], m & scorable[other])[:2])
                    ch = np.nanmean(np.array(ch), axis=0)
                    rows.append({"target": target, "target_filter": tname, "recording": rname, "noise_type": gname,
                                 "n_samples": n, "median_abs_err_deg": round(err_deg, 1), "plv": round(plv, 3),
                                 "chance_median_abs_err_deg": round(ch[0], 1), "chance_plv": round(ch[1], 3)})
    return pd.DataFrame(rows)
