"""Visual check of the pause rule: random examples of confirmed pauses and airflow-flat-only stretches.

For each kind, 12 stretches are drawn at random (fixed seed), 2 per mouse so all mice are covered.
Each example shows +-2 s around the stretch: thermistor, airflow, LFP (normalized inputs, top to
bottom), with the stretch shaded (red = confirmed pause, gold = airflow-flat-only).
Nothing is changed: this only READS processed/*.npz.

Run from the repo root:  uv run python scripts/maskedSensor/05a_check_pause_samples.py [seed]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "masked_model"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0     # e.g.  ... 05a_check_pause_samples.py 1
FS, PAD_S, PER_MOUSE = 100, 2, 2
SUFFIX = f"_seed{SEED}" if SEED else ""
rng = np.random.default_rng(SEED)                 # fixed seed -> same examples every run


def runs(mask):
    """Start / end (end exclusive) sample of every stretch of True."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(edges == 1)[0], np.where(edges == -1)[0]


# Collect every stretch of both kinds, grouped by mouse.
events = {"confirmed": {}, "flatonly": {}}
for npz in sorted((ROOT / "processed").glob("M*_*.npz")):
    d = np.load(npz)
    mouse = npz.stem.split("_")[0]
    for kind, key in [("confirmed", "pause"), ("flatonly", "airflow_flat_only")]:
        for s, e in zip(*runs(d[key])):
            events[kind].setdefault(mouse, []).append((npz.stem, s, e))

titles = {"confirmed": ("confirmed pauses", "red", f"pause_samples_confirmed{SUFFIX}.png"),
          "flatonly": ("airflow-flat-only stretches", "gold", f"pause_samples_flatonly{SUFFIX}.png")}
for kind, (name, color, fname) in titles.items():
    picks = []
    for mouse in sorted(events[kind]):            # 2 random stretches per mouse
        pool = events[kind][mouse]
        idx = rng.choice(len(pool), size=min(PER_MOUSE, len(pool)), replace=False)
        picks += [pool[i] for i in sorted(idx)]
    ncol, nrow = 3, int(np.ceil(len(picks) / 3))
    fig = plt.figure(figsize=(6 * ncol, 4.2 * nrow))
    outer = fig.add_gridspec(nrow, ncol, hspace=0.45, wspace=0.18)
    cache = {}
    for n, (stem, s, e) in enumerate(picks):
        if stem not in cache:
            cache = {stem: np.load(ROOT / "processed" / f"{stem}.npz")}   # one recording in memory at a time
        d = cache[stem]
        lo, hi = max(0, s - PAD_S * FS), min(len(d["pause"]), e + PAD_S * FS)
        t = np.arange(lo, hi) / FS
        inner = outer[n // ncol, n % ncol].subgridspec(3, 1, hspace=0.08)
        for i, sensor in enumerate(["thermistor", "airflow", "lfp"]):
            ax = fig.add_subplot(inner[i])
            if d["missing"][i]:
                ax.text(0.5, 0.5, f"{sensor} missing", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.plot(t, d["x"][lo:hi, i], lw=0.8, color="tab:blue")
            ax.axvspan(s / FS, e / FS, color=color, alpha=0.3, lw=0)
            ax.set_xlim(t[0], t[-1])
            ax.set_ylabel(sensor[:2] if sensor != "lfp" else "lfp", fontsize=8)
            ax.tick_params(labelsize=7, labelbottom=(i == 2))
            if i == 0:
                mouse, session = stem.split("_", 1)
                ax.set_title(f"{mouse} {session[:10]}  {s / FS:.1f}-{e / FS:.1f} s ({(e - s) / FS:.2f} s)", fontsize=9)
    fig.suptitle(f"{name}: random examples (2 per mouse, seed {SEED}); shaded = the stretch, window = +-{PAD_S} s", y=0.995)
    fig.savefig(OUT / fname, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / fname}  ({len(picks)} examples)")
