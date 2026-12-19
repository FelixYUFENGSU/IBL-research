"""Is the EMG-based "movement" threshold (emg_rel > 3) sensible? Look at the biggest airflow spikes.

Airflow spikes are probably movement artifacts, so muscle activity (emg_rel = EMG envelope divided by
the session's median) should rise around them. Plot emg_rel +-3 s around the 5 largest airflow spikes
of M3/2026-07-22_15-13-00_000, with the 3.0 threshold line. Also prints each recording's 99th
percentile of emg_rel (if it is far below 3, the threshold almost never fires in that recording).

Run from the repo root:  uv run python scripts/maskedSensor/08_emg_check.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

from ibl.preprocess import bandpass, to_100hz

ROOT = Path(__file__).resolve().parents[2]
FS, PAD_S, N_SPIKES, MIN_SEP_S = 100, 3, 5, 10

print("99th percentile of emg_rel per recording (and % of samples above 3):")
for f in sorted((ROOT / "processed").glob("M*_*.npz")):
    e = np.load(f)["emg_rel"]
    print(f"  {f.stem:34s} p99 = {np.percentile(e, 99):5.2f}   above 3: {100 * (e > 3).mean():5.2f}%")

stem = "M3_2026-07-22_15-13-00_000"
d = np.load(ROOT / "processed" / f"{stem}.npz")
emg_rel = d["emg_rel"]
# Airflow spikes: biggest values of the band-passed airflow (before clipping), at least 10 s apart.
raw = np.load(ROOT / "data" / "M3" / "2026-07-22_15-13-00_000" / "alf" / "_cavelli_airflow.signal.npy", mmap_mode="r")
af = to_100hz(bandpass(np.asarray(raw, dtype=np.float64), 0.5, 15))[: len(emg_rel)]
order = np.argsort(-np.abs(af))
spikes = []
for i in order:                                   # greedy: take the largest, skip anything within 10 s of a chosen one
    if i > PAD_S * FS and i < len(af) - PAD_S * FS and all(abs(i - j) > MIN_SEP_S * FS for j in spikes):
        spikes.append(i)
    if len(spikes) == N_SPIKES:
        break

smooth = uniform_filter1d(emg_rel.astype(np.float64), int(0.25 * FS))           # the 0.25-s smoothing used for "movement"
fig, axes = plt.subplots(1, N_SPIKES, figsize=(4.2 * N_SPIKES, 3.6))
for ax, i in zip(axes, sorted(spikes)):
    sl = slice(i - PAD_S * FS, i + PAD_S * FS)
    t = np.arange(sl.start, sl.stop) / FS
    ax.plot(t, emg_rel[sl], color="tab:purple", lw=0.7, label="emg_rel")
    ax.plot(t, smooth[sl], color="k", lw=1.2, label="smoothed 0.25 s")
    ax.axhline(3.0, color="red", ls="--", lw=1, label="threshold 3.0")
    ax.axvline(i / FS, color="tab:green", lw=0.8, alpha=0.7)
    ax.set_title(f"airflow spike at {i / FS:.0f} s", fontsize=9)
    ax.set_xlabel("time (s)")
    ax2 = ax.twinx()
    ax2.plot(t, af[sl], color="tab:green", lw=0.5, alpha=0.5)       # airflow (right axis), to see the spike itself
    ax2.set_yticks([])
axes[0].set_ylabel("emg_rel (x session median)")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle(f"{stem}: EMG around the 5 largest airflow spikes (green line = spike, faint green = airflow)")
fig.tight_layout()
out = ROOT / "results" / "masked_model" / "emg_check_M3.png"
fig.savefig(out, dpi=100)
print("saved", out)
for i in sorted(spikes):
    print(f"  spike {i / FS:7.1f} s: max smoothed emg_rel within +-0.5 s = {smooth[i - 50:i + 51].max():.2f}")
