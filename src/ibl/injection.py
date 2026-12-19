"""Scoring helpers for the noise-injection test (see scripts/maskedSensor/08_noise_injection.py).

`processed/injection_test.npz` holds a BANK of clean test windows plus many corrupted CASES. A case
= one clean window + one target sensor + one corrupted visible sensor (a stretch of it is damaged)
+ a corruption type and length. `evaluate_injection(predict_fn)` scores any model on all cases the
same way, so later models can be compared with the baseline.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INJECTION_PATH = ROOT / "processed" / "injection_test.npz"
SENSORS = ["thermistor", "airflow", "lfp"]


def build_batch(inj, idx):
    """Rebuild full model inputs for cases `idx`: dict of arrays with shape (B, 400, 3) etc.

    Keys: x (normalized signals), cos / sin (phases of the SOURCE sensors), quality (bool), missing (B, 3),
    target (B,). The corrupted sensor's channel holds the corrupted signal / recomputed phase /
    recomputed quality flag. The TARGET channel is hidden (zeros, quality False): the model must
    predict its phase from the other two.
    """
    idx = np.asarray(idx)
    b = inj["bank_idx"][idx]
    x, cos, sin, q = (inj[f"bank_{k}"][b].copy() for k in ("x", "cos", "sin", "quality"))
    ar, s, t = np.arange(len(idx)), inj["sensor"][idx], inj["target"][idx]
    x[ar, :, s] = inj["x_c"][idx]
    cos[ar, :, s] = inj["cos_c"][idx]
    sin[ar, :, s] = inj["sin_c"][idx]
    q[ar, :, s] = inj["q_c"][idx]
    for a in (x, cos, sin):
        a[ar, :, t] = 0                                   # hide the target sensor
    q[ar, :, t] = False
    # corrupt_sensor / corrupt_mask are the TRUE corruption (only for the oracle baseline; real models must
    # not use them): which visible sensor was damaged and over which samples (empty for type "clean").
    corrupt = inj["stretch"][idx] & (inj["type"][idx] > 0)[:, None]
    return dict(x=x, cos=cos, sin=sin, quality=q, missing=inj["bank_missing"][b], target=t,
                corrupt_sensor=s, corrupt_mask=corrupt)


def evaluate_injection(predict_fn, path=INJECTION_PATH, batch_size=2048):
    """Score `predict_fn` on the injection test. Returns a DataFrame.

    predict_fn(batch) -> predicted phase in radians, shape (B, 400) for the target sensor of each case
    (NaN where it makes no prediction; those samples are not scored). `batch` is from `build_batch`.
    For every test recording (and "ALL" pooled) x target x corruption type x length L, the median absolute phase error (degrees) and the
    PLV (phase-locking value between prediction and truth, 1 = perfect) are computed (a) inside the
    corrupted stretch only and (b) over the whole window. Type "clean" = same windows / stretches /
    visible sensor with NO corruption (the reference).
    """
    inj = dict(np.load(path))
    types = [str(t) for t in inj["type_names"]]
    recs = sorted(set(inj["bank_rec"]))
    rec_of_case = np.array([recs.index(r) for r in inj["bank_rec"]])[inj["bank_idx"]]      # test recording of each case
    n = len(inj["target"])
    errs = {}                                             # (target, type, L, region) -> list of error arrays
    for i0 in range(0, n, batch_size):
        idx = np.arange(i0, min(n, i0 + batch_size))
        batch = build_batch(inj, idx)
        pred = predict_fn(batch)
        b, t = inj["bank_idx"][idx], inj["target"][idx]
        true = np.angle(inj["bank_cos"][b][np.arange(len(idx)), :, t] + 1j * inj["bank_sin"][b][np.arange(len(idx)), :, t])
        err = np.angle(np.exp(1j * (pred - true)))        # wrapped to -pi..pi
        ok = np.isfinite(pred)
        stretch = inj["stretch"][idx]
        code = ((rec_of_case[idx] * 3 + t.astype(int)) * 10 + inj["type"][idx]) * 1000 + inj["L"][idx]
        for c in np.unique(code):
            rows = code == c
            rt = int(c // 10000)                                   # = recording * 3 + target
            key = (rt // 3, rt % 3, int((c // 1000) % 10), int(c % 1000))
            e_rows, ok_rows = err[rows], ok[rows]
            errs.setdefault(key + ("window",), []).append(e_rows[ok_rows])                      # whole window
            errs.setdefault(key + ("stretch",), []).append(e_rows[ok_rows & stretch[rows]])     # corrupted stretch only
    rows = []
    pooled = {}                                           # recording "ALL" = everything pooled
    for (r, t, ty, L, region), lst in sorted(errs.items()):
        pooled.setdefault((t, ty, L, region), []).extend(lst)
    items = [("ALL",) + k + (v,) for k, v in sorted(pooled.items())] + \
            [(recs[r],) + (t, ty, L, region, lst) for (r, t, ty, L, region), lst in sorted(errs.items())]
    for rec, t, ty, L, region, lst in items:
        e = np.concatenate(lst)
        if len(e) == 0:
            continue
        rows.append({"recording": rec, "target": SENSORS[t], "type": types[ty], "L_s": L / 100, "region": region,
                     "n_samples": len(e), "median_abs_err_deg": round(float(np.degrees(np.median(np.abs(e)))), 1),
                     "plv": round(float(np.abs(np.mean(np.exp(1j * e)))), 3)})
    return pd.DataFrame(rows)
