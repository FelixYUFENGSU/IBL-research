"""Tiebreaker for the thermistor target: airflow dips as a third, independent breath count.

For every non-overlapping 5-s window (same windows as 03_check_phase_target.py, but now ALSO
requiring airflow quality OK, so airflow dips are meaningful; no pause samples), count:
  * thermistor Hilbert cycles  (phase wraps from near +pi to near -pi)
  * thermistor breath peaks    (thermistorTruth detector)
  * airflow dips               (same detector on NEGATED airflow)
Then per recording: median dips/Hilbert and dips/peaks, over all windows and over only the windows
where Hilbert and peaks differ by more than 1. If dips sit closer to Hilbert than to peaks in those
windows, the Hilbert phase is the better breath count (peaks overcount ripples), and vice versa.

Run from the repo root:  uv run python scripts/maskedSensor/05_tiebreak.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ibl.preprocess import airflow_dips, breath_peaks

ROOT = Path(__file__).resolve().parents[2]
FS, WIN_S = 100, 5
W = WIN_S * FS


def raw(mouse, session, sensor):
    x = np.load(ROOT / "data" / mouse / session / "alf" / f"_cavelli_{sensor}.signal.npy", mmap_mode="r")
    return np.asarray(x, dtype=np.float64)       # read-only, one channel at a time


def per_window(idx, nw, n):
    """Number of events (sample indices `idx`) in each window."""
    idx = idx[idx < nw * W]
    return np.bincount(idx // W, minlength=nw)


rows = []
for npz in sorted((ROOT / "processed").glob("M*_*.npz")):
    d = np.load(npz)
    mouse, session = npz.stem.split("_", 1)
    n = len(d["pause"])
    # Valid sample: no pause, thermistor AND airflow quality OK.
    valid = ~d["pause"] & d["quality"][:, 0] & d["quality"][:, 1]
    phase = np.arctan2(d["sin"][:, 0], d["cos"][:, 0])
    wrap = (phase[:-1] > np.pi / 2) & (phase[1:] < -np.pi / 2) & valid[:-1] & valid[1:]
    wrap_idx = np.where(wrap)[0] + 1
    peaks = breath_peaks(raw(mouse, session, "thermistor"))
    dips = airflow_dips(raw(mouse, session, "airflow"))
    nw = n // W
    full = valid[: nw * W].reshape(nw, W).all(axis=1)           # windows valid all the way through
    h, p, a = (per_window(i, nw, n)[full] for i in (wrap_idx, peaks, dips))
    dis = np.abs(h - p) > 1                                      # windows where the thermistor counts disagree
    ratio = lambda num, den: float(np.median(num[den > 0] / den[den > 0])) if (den > 0).any() else np.nan
    valid_s = valid.sum() / FS
    rows.append({
        "recording": f"{mouse}/{session}", "n_windows": int(full.sum()), "n_disagree": int(dis.sum()),
        "dips_per_s": round(valid[dips[dips < n]].sum() / valid_s, 2),
        "dips_per_hilbert_all": round(ratio(a, h), 2), "dips_per_peaks_all": round(ratio(a, p), 2),
        "dips_per_hilbert_disagree": round(ratio(a[dis], h[dis]), 2), "dips_per_peaks_disagree": round(ratio(a[dis], p[dis]), 2),
        # In the disagreeing windows, which thermistor count is closer to the airflow dip count?
        "pct_disagree_dips_closer_to_hilbert": round(100 * np.mean(np.abs(a[dis] - h[dis]) < np.abs(a[dis] - p[dis])), 1) if dis.any() else np.nan,
        "pct_disagree_dips_closer_to_peaks": round(100 * np.mean(np.abs(a[dis] - p[dis]) < np.abs(a[dis] - h[dis])), 1) if dis.any() else np.nan,
    })
    print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "masked_model" / "tiebreak.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
print("\nmedian over recordings:\n", df.drop(columns="recording").median().round(2).to_string())
