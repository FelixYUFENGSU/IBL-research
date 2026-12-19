"""Step 1 check: plot preprocessed signals for clean / messy / both-quiet windows by eye.

For M1/2026-06-18_16-25-09_000: 295-300 s (clean), 90-95 s (messy), 85-95 s (both quiet periods).
One row per sensor, one column per window. Blue = normalized input, orange (right axis) = phase,
grey shading = quality NOT OK for that sensor, red = confirmed pause (airflow flat and
no thermistor breaths), gold (airflow row only) = airflow flat but the thermistor still breathes.

Run from the repo root:  uv run python scripts/maskedSensor/02_check_preprocess.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                         # draw to a file, no window
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "processed" / "M1_2026-06-18_16-25-09_000.npz")
fs = float(d["fs"])
sensors = [str(s) for s in d["sensors"]]
WINDOWS = {"clean": (295, 300), "messy": (90, 95), "both quiet periods": (85, 95)}


def shade(ax, t, mask, color, alpha):
    """Shade every stretch where `mask` is True."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        ax.axvspan(t[s], t[min(e, len(t) - 1)], color=color, alpha=alpha, lw=0)


fig, axes = plt.subplots(3, 3, figsize=(19, 8.5), sharex="col")
for col, (label, (t0, t1)) in enumerate(WINDOWS.items()):
    sl = slice(int(t0 * fs), int(t1 * fs))
    t = np.arange(sl.start, sl.stop) / fs
    for row, name in enumerate(sensors):
        ax = axes[row, col]
        ax.plot(t, d["x"][sl, row], color="tab:blue", lw=1)
        ax.set_ylabel("normalized input")
        # Phase from cos/sin; break the line where the angle wraps from +pi to -pi.
        ph = np.arctan2(d["sin"][sl, row], d["cos"][sl, row])
        ph[np.r_[False, np.abs(np.diff(ph)) > np.pi]] = np.nan
        ax2 = ax.twinx()
        ax2.plot(t, ph, color="tab:orange", lw=0.6)
        ax2.set_ylim(-np.pi, np.pi)
        ax2.set_ylabel("phase (rad)")
        shade(ax, t, ~d["quality"][sl, row], "grey", 0.3)
        shade(ax, t, d["pause"][sl], "red", 0.2)
        if name == "airflow":                      # flat-only is an airflow failure: show it on that row only
            shade(ax, t, d["airflow_flat_only"][sl], "gold", 0.45)
        ax.set_title(f"{name}: {label} window {t0}-{t1} s", fontsize=10)
    axes[-1, col].set_xlabel("time (s)")

fig.legend(handles=[Patch(color="grey", alpha=0.3, label="quality NOT OK"),
                    Patch(color="red", alpha=0.2, label="confirmed pause"),
                    Patch(color="gold", alpha=0.45, label="airflow-flat-only (airflow row)"),
                    plt.Line2D([], [], color="tab:blue", label="normalized input"),
                    plt.Line2D([], [], color="tab:orange", label="phase")],
           loc="upper right", ncol=6)
fig.suptitle("M1/2026-06-18_16-25-09_000 — preprocessing check", y=1.0)
fig.tight_layout()
out = ROOT / "results" / "masked_model" / "preprocess_check_000.png"
fig.savefig(out, dpi=110)
print("saved", out)

# Print every confirmed pause / airflow-flat-only stretch in the first 300 s (for the notes).
for key, label in [("pause", "PAUSE    "), ("airflow_flat_only", "FLAT-ONLY")]:
    edges = np.diff(np.r_[0, d[key].astype(int), 0])
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if s / fs < 300:
            print(f"{label} {s / fs:7.2f} - {e / fs:7.2f} s")
