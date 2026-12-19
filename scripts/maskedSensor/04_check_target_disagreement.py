"""Step 1 check: look at the 5-s windows where thermistor Hilbert cycles and breath peaks disagree most.

Same windows and exclusions as 03_check_phase_target.py (non-overlapping 5-s windows that are
fully valid: no pause, thermistor quality OK). For M1 _000 (reference), M3, M5 and M6 (worst
agreement) the 3 windows with the largest |cycles - peaks| are plotted:
blue = normalized thermistor input, orange (right axis) = Hilbert phase,
black dots = detected thermistor breath peaks, red triangles = airflow dips (on the faint green airflow trace), dashed grey lines = phase wraps (one Hilbert cycle each).

Run from the repo root:  uv run python scripts/maskedSensor/04_check_target_disagreement.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ibl.preprocess import airflow_dips, breath_peaks   # copy of the thermistorTruth breath detector

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ["M1_2026-06-18_16-25-09_000", "M3_2026-07-22_15-13-00_000",
              "M5_2026-07-23_10-39-38_001", "M6_2026-08-05_16-44-36_000"]
FS, WIN_S, N_WORST = 100, 5, 3
W = WIN_S * FS

fig, axes = plt.subplots(len(RECORDINGS), N_WORST, figsize=(5.5 * N_WORST, 3.2 * len(RECORDINGS)))
for r, stem in enumerate(RECORDINGS):
    d = np.load(ROOT / "processed" / f"{stem}.npz")
    mouse, session = stem.split("_", 1)
    # Thermistor = column 0. Valid sample = not in a pause and thermistor quality OK.
    valid = ~d["pause"] & d["quality"][:, 0]
    x = d["x"][:, 0]
    phase = np.arctan2(d["sin"][:, 0], d["cos"][:, 0])
    # A "wrap" = phase jumps from near +pi to near -pi, counted only if both samples are valid.
    wrap = (phase[:-1] > np.pi / 2) & (phase[1:] < -np.pi / 2) & valid[:-1] & valid[1:]
    wrap_idx = np.where(wrap)[0] + 1
    raw = np.load(ROOT / "data" / mouse / session / "alf" / "_cavelli_thermistor.signal.npy", mmap_mode="r")
    peak_idx = breath_peaks(np.asarray(raw, dtype=np.float64))
    peak_idx = peak_idx[peak_idx < len(x)]
    # Airflow dips: the same detector on NEGATED airflow (an independent breath count).
    af_raw = np.load(ROOT / "data" / mouse / session / "alf" / "_cavelli_airflow.signal.npy", mmap_mode="r")
    dip_idx = airflow_dips(np.asarray(af_raw, dtype=np.float64))
    dip_idx = dip_idx[dip_idx < len(x)]
    af = d["x"][:, 1]
    n_dips = np.bincount(dip_idx[dip_idx < nw_ * W] // W, minlength=nw_) if (nw_ := len(x) // W) else None

    nw = len(x) // W
    full_valid = valid[: nw * W].reshape(nw, W).all(axis=1)
    h = np.bincount(wrap_idx[wrap_idx < nw * W] // W, minlength=nw)
    p = np.bincount(peak_idx[peak_idx < nw * W] // W, minlength=nw)
    diff = np.where(full_valid, np.abs(h - p), -1)               # invalid windows can never be "worst"
    worst = np.argsort(diff)[::-1][:N_WORST]
    print(f"{mouse}/{session}: worst windows (start s: cycles vs peaks) ->",
          ", ".join(f"{w * WIN_S}s: {h[w]} vs {p[w]}" for w in worst))
    for c, w in enumerate(worst):
        ax = axes[r, c]
        sl = slice(w * W, (w + 1) * W)
        t = np.arange(sl.start, sl.stop) / FS
        ax.plot(t, x[sl], color="tab:blue", lw=1)
        pk = peak_idx[(peak_idx >= sl.start) & (peak_idx < sl.stop)]
        ax.plot(pk / FS, x[pk], "ko", ms=4)                       # detected breaths
        ax.plot(t, af[sl], color="tab:green", lw=0.6, alpha=0.45)  # airflow, same scale (clipped at +-10)
        dp = dip_idx[(dip_idx >= sl.start) & (dip_idx < sl.stop)]
        ax.plot(dp / FS, af[dp], "v", color="red", ms=4)          # airflow dips
        for wi in wrap_idx[(wrap_idx >= sl.start) & (wrap_idx < sl.stop)]:
            ax.axvline(wi / FS, color="grey", ls="--", lw=0.7)    # one Hilbert cycle completed
        ax.set_ylabel("normalized input")
        ph = phase[sl].copy()
        ph[np.r_[False, np.abs(np.diff(ph)) > np.pi]] = np.nan    # break the line at wraps
        ax2 = ax.twinx()
        ax2.plot(t, ph, color="tab:orange", lw=0.7)
        ax2.set_ylim(-np.pi, np.pi)
        ax2.set_ylabel("phase (rad)")
        ax.set_title(f"{mouse} {session[:10]} {w * WIN_S}-{(w + 1) * WIN_S} s: "
                     f"Hilbert = {h[w]}, peaks = {p[w]}, airflow dips = {n_dips[w]}", fontsize=9)
        ax.set_xlabel("time (s)")

fig.suptitle("Thermistor: windows where Hilbert cycles and breath peaks disagree most", y=1.0)
fig.tight_layout()
out = ROOT / "results" / "masked_model" / "target_disagreement.png"
fig.savefig(out, dpi=100)
print("saved", out)
