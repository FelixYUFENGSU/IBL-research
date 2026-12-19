"""Cut the processed recordings into 4-s windows and split them into train / val / test.

Window = 400 samples at 100 Hz (4 s), step 1 s (so neighbouring windows overlap 75%).
The split is BY RECORDING, never by window: neighbouring windows share 3 of their 4 seconds, so
splitting by window would put almost-identical data in train and test (leakage). The test set
includes M6, a mouse never seen in training.

Per-sample noise types are stored as `noise_type` (windows, 400, 3): the last axis is the TARGET sensor.
Output: processed/windows_{train,val,test}.npz and processed/splits.json.
Run from the repo root:  uv run python scripts/maskedSensor/06_make_windows.py
"""
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "processed"
FS, WIN, STEP = 100, 400, 100                     # 4-s windows, 1-s step

TEST = ["M6/2026-08-05_16-44-36_000", "M3/2026-07-22_15-13-00_000"]
VAL = ["M4/2026-07-16_12-13-12_002"]
recordings = sorted(f"{p.stem.split('_', 1)[0]}/{p.stem.split('_', 1)[1]}" for p in PROC.glob("M*_*.npz"))
split_of = {r: "test" if r in TEST else "val" if r in VAL else "train" for r in recordings}
json.dump({s: [r for r in recordings if split_of[r] == s] for s in ["train", "val", "test"]},
          open(PROC / "splits.json", "w"), indent=1)

# Thresholds for the "noisy" label.
BAD_QUALITY_FRAC = 0.10      # more than 10% bad-quality samples on any available sensor
EMG_REL_HIGH = 3             # muscle activity above 3x the session's median ...
EMG_MIN_SAMPLES = 25         # ... for more than 0.25 s (25 samples at 100 Hz, in total within the window)


def windows(a):
    """View of `a` (time on axis 0) as overlapping windows: (n_windows, WIN, ...)."""
    v = sliding_window_view(a, WIN, axis=0)[::STEP]          # (nw, ..., WIN)
    return np.moveaxis(v, -1, 1)                              # time axis next to the window axis


def lfp_rereferenced(rec):
    """Was the LFP channel we use (column 0) re-referenced in this recording? (from the metadata)"""
    mouse, session = rec.split("/")
    meta = json.loads((ROOT / "data" / "all_metadata" / f"{mouse}_{session}.json").read_text())
    return meta["channels"]["lfp_channels"][0] in meta["processing"]["rereferencing"].get("channels_rereferenced", [])


# Count windows first so each split's arrays can be allocated once (saves memory).
n_win = {}
for r in recordings:
    n = len(np.load(PROC / f"{r.replace('/', '_')}.npz")["pause"])
    n_win[r] = (n - WIN) // STEP + 1
out = {}
for split in ["train", "val", "test"]:
    total = sum(n_win[r] for r in recordings if split_of[r] == split)
    out[split] = dict(
        x=np.zeros((total, WIN, 3), np.float32), cos=np.zeros((total, WIN, 3), np.float32),
        sin=np.zeros((total, WIN, 3), np.float32), quality=np.zeros((total, WIN, 3), bool),
        pause=np.zeros((total, WIN), bool), target_conf=np.zeros((total, WIN), bool),
        target_conf_1s=np.zeros((total, WIN), bool), noise_type=np.zeros((total, WIN, 3), np.int8),
        noise_quality=np.zeros(total, bool), noise_pause=np.zeros(total, bool), noise_emg=np.zeros(total, bool),
        emg_rel=np.zeros((total, WIN), np.float32), missing=np.zeros((total, 3), bool),
        rec_id=np.zeros(total, np.int16), mouse=np.empty(total, "U3"), lfp_reref=np.zeros(total, bool),
        start_s=np.zeros(total, np.float32), noisy=np.zeros(total, bool))
    out[split]["_fill"] = 0

for rec_id, r in enumerate(recordings):
    d = np.load(PROC / f"{r.replace('/', '_')}.npz")
    o = out[split_of[r]]
    i0, nw = o["_fill"], n_win[r]
    sl = slice(i0, i0 + nw)
    o["x"][sl], o["cos"][sl], o["sin"][sl] = windows(d["x"]), windows(d["cos"]), windows(d["sin"])
    o["quality"][sl] = windows(d["quality"])
    o["pause"][sl], o["target_conf"][sl] = windows(d["pause"]), windows(d["target_conf"])
    o["target_conf_1s"][sl] = windows(d["target_conf_1s"])
    o["noise_type"][sl] = windows(d["noise_type"])        # per SAMPLE and per target: 0 calm, 1 near_pause, 2 artifact
    o["emg_rel"][sl] = windows(d["emg_rel"])
    o["missing"][sl] = d["missing"]
    o["rec_id"][sl], o["mouse"][sl] = rec_id, r.split("/")[0]
    o["lfp_reref"][sl] = lfp_rereferenced(r)
    o["start_s"][sl] = np.arange(nw) * STEP / FS
    # NOISY if any of: >10% bad-quality samples on any AVAILABLE sensor, any pause sample,
    # or high muscle activity (emg_rel > 3) for more than 0.25 s in total. Otherwise CALM.
    bad_frac = (~o["quality"][sl]).mean(axis=1)                          # (nw, 3) share of bad samples per sensor
    bad_frac[:, d["missing"]] = 0                                         # a missing sensor does not make a window noisy
    emg_high = (o["emg_rel"][sl] > EMG_REL_HIGH).sum(axis=1) > EMG_MIN_SAMPLES
    # Keep the three reasons separately ("noise types"); a window can have more than one.
    o["noise_quality"][sl] = (bad_frac > BAD_QUALITY_FRAC).any(axis=1)
    o["noise_pause"][sl] = o["pause"][sl].any(axis=1)
    o["noise_emg"][sl] = emg_high
    o["noisy"][sl] = o["noise_quality"][sl] | o["noise_pause"][sl] | o["noise_emg"][sl]
    o["_fill"] = i0 + nw

for split, o in out.items():
    o.pop("_fill")
    np.savez(PROC / f"windows_{split}.npz", recordings=np.array(recordings), **o)
    recs = [r for r in recordings if split_of[r] == split]
    nt = o["noise_type"][:, :, 0]                          # shares for the thermistor as target
    print("       per-sample noise (thermistor target): " + ", ".join(
        f"{n} {100 * (nt == c).mean():.1f}%" for c, n in {0: "calm", 1: "near_pause", 2: "artifact"}.items()))
    print(f"{split:5s}: {len(o['noisy']):6d} windows ({len(recs)} recordings), {100 * o['noisy'].mean():.1f}% noisy "
          f"(bad quality {100 * o['noise_quality'].mean():.1f}%, pause {100 * o['noise_pause'].mean():.1f}%)   {recs}")
