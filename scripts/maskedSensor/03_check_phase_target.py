"""Step 1 check: does the Hilbert phase (1-15 Hz) turn once per breath?

If it does, the thermistor phase can be used as the ground-truth target. Two counts are compared:
  * Hilbert cycles = how many times the phase wraps around (from +pi to -pi)
  * breath peaks   = peaks found by the thermistorTruth breath detector
For thermistor, airflow and lfp. Samples inside a pause or with bad quality are left out.

Run from the repo root:  uv run python scripts/maskedSensor/03_check_phase_target.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
DATA, PROC = ROOT / "data", ROOT / "processed"
RES = ROOT / "results" / "masked_model"

# ---- breath detector: COPIED from scripts/thermistorTruth/breathing_rate_marimo.py ----------
# (that file is a notebook, so it can't be imported; the original is not modified).
# Parameters are the same as there.
FS_RAW = 1000
DETECT_BAND, MIN_GAP_S, PROM_K, SCALE_WIN_S = (0.5, 15), 0.07, 0.5, 10


def bandpass_ba(x, lo, hi, order=3):
    b, a = signal.butter(order, [lo, hi], btype="band", fs=FS_RAW)
    return signal.filtfilt(b, a, x)


def local_scale(x, block_s=SCALE_WIN_S):
    # "Typical signal size" (MAD) in consecutive 10-s blocks, interpolated to one value per sample.
    B = int(block_s * FS_RAW)
    centers, mads = [], []
    for s in np.arange(0, len(x), B):
        seg = x[s:s + B]
        mads.append(np.median(np.abs(seg - np.median(seg))))
        centers.append(s + len(seg) / 2)
    return np.interp(np.arange(len(x)), centers, mads)


def detect_breaths(x_filtered, prom_k=PROM_K, min_gap_s=MIN_GAP_S, scale=None):
    """Sample indices of detected breaths (peaks standing out by >= prom_k * local scale)."""
    if scale is None:
        scale = local_scale(x_filtered)
    peaks, props = signal.find_peaks(x_filtered, distance=int(min_gap_s * FS_RAW),
                                     prominence=0, wlen=2 * FS_RAW)
    return peaks[props["prominences"] >= prom_k * scale[peaks]]


def load_raw(alf, sensor):
    x = np.load(alf / f"_cavelli_{sensor}.signal.npy", mmap_mode="r")   # read-only, one channel
    if sensor == "lfp":
        x = x[:, 0]
    return np.asarray(x, dtype=np.float64)


# Peak rates the thermistorTruth notebook saved (whole recording, nothing excluded).
rates = pd.read_csv(ROOT / "results" / "breathing_rate" / "rates_per_session.csv")

WIN_S = 5            # window length, same as the notebook
FS = 100             # processed sampling rate
rows = []
for npz in sorted(PROC.glob("M*_*.npz")):
    d = np.load(npz)
    mouse, session = npz.stem.split("_", 1)
    rec = f"{mouse}/{session}"
    alf = DATA / mouse / session / "alf"
    sensors = [str(s) for s in d["sensors"]]
    n = len(d["pause"])
    for i, name in enumerate(sensors):
        if d["missing"][i]:
            continue
        # Valid sample = not in a pause and quality OK for THIS sensor.
        valid = ~d["pause"] & d["quality"][:, i]
        phase = np.arctan2(d["sin"][:, i], d["cos"][:, i])
        # A "wrap" = phase jumps from near +pi to near -pi (one full cycle done).
        # Count it only if both samples around the jump are valid.
        wrap = (phase[:-1] > np.pi / 2) & (phase[1:] < -np.pi / 2) & valid[:-1] & valid[1:]
        wrap_idx = np.where(wrap)[0] + 1                        # 100-Hz sample of each wrap

        # Breath peaks, recomputed with the same detector (needs the 1000-Hz raw signal).
        xf = bandpass_ba(load_raw(alf, name), *DETECT_BAND)
        peaks = detect_breaths(xf)                              # 1000-Hz sample indices
        peak_idx = peaks // 10                                  # -> 100-Hz sample index
        peak_idx = peak_idx[peak_idx < n]
        valid_s = valid.sum() / FS

        # Per 5-s window (non-overlapping): only windows that are valid all the way through.
        W = WIN_S * FS
        nw = n // W
        vw = valid[: nw * W].reshape(nw, W).all(axis=1)
        h_cnt = np.bincount(wrap_idx[wrap_idx < nw * W] // W, minlength=nw)
        p_cnt = np.bincount(peak_idx[peak_idx < nw * W] // W, minlength=nw)
        h, p = h_cnt[vw], p_cnt[vw]
        ratio = h[p > 0] / p[p > 0]
        csv_rate = rates[(rates.recording == rec) & (rates.sensor == name)].breaths_per_s.iloc[0]
        rows.append({
            "recording": rec, "sensor": name,
            "valid_pct": round(100 * valid.mean(), 1),
            "hilbert_cycles_per_s": round(len(wrap_idx) / valid_s, 2),
            "peaks_per_s_valid": round(valid[peak_idx].sum() / valid_s, 2),     # same samples as the Hilbert count
            "peaks_per_s_csv": round(csv_rate, 2),                              # whole recording, from thermistorTruth
            "peaks_per_s_recomputed_all": round(len(peaks) / (len(xf) / FS_RAW), 2),  # should match the csv
            "n_windows": int(vw.sum()),
            "median_window_ratio": round(float(np.median(ratio)), 2),           # Hilbert cycles / peaks
            "pct_windows_differ_gt1": round(100 * np.mean(np.abs(h - p) > 1), 1),
        })
        print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(RES / "phase_target_check.csv", index=False)
print()
print(df.to_string(index=False))
print("\nmedian over recordings:")
print(df.groupby("sensor")[["hilbert_cycles_per_s", "peaks_per_s_valid", "median_window_ratio", "pct_windows_differ_gt1"]].median())
