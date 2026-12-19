"""Step 1 of the masked-sensor model: turn raw recordings into model-ready arrays.

For every recording in data/M*/*/alf (read-only) this writes processed/<mouse>_<session>.npz
and one row in results/masked_model/preprocess_summary.csv.

Run from the repo root:  uv run python scripts/maskedSensor/01_preprocess.py
"""
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ibl.preprocess import (CONFIRM_PROM_K, PROM_K, QUAL_HIGH, bandpass, breath_peaks, emg_envelope, hilbert_phase,
                            pause_label, quality_flag, robust_normalize, sample_noise_types, target_confidence,
                            target_confidence_centred, to_100hz)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "processed"
RES = ROOT / "results" / "masked_model"
OUT.mkdir(exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

SENSORS = ["thermistor", "airflow", "lfp"]   # column order in every output array

# Recordings where a sensor is treated as missing even though it has numbers in it.
# LFP PLV with other sensors was at chance in this recording.
LFP_MISSING = {"M2/2026-06-26_13-50-42_000"}


def load_sensor(alf, name):
    """Read ONE channel as float64. mmap_mode='r' means the file is not loaded all at once."""
    x = np.load(alf / f"_cavelli_{name}.signal.npy", mmap_mode="r")
    if x.ndim == 2:
        x = x[:, 0]                          # lfp / emg: use column 0 only
    return np.asarray(x, dtype=np.float64)


def emg_derivation(key):
    """Say in words what EMG column 0 is, from the recording's metadata file."""
    mouse, session = key.split("/")
    meta = json.loads((DATA / "all_metadata" / f"{mouse}_{session}.json").read_text())
    ch0 = meta["channels"]["emg_channels_monopolar"][0]          # column 0 = first listed EMG channel
    rr = meta["processing"]["rereferencing"]
    if not rr.get("applied"):
        return f"{ch0} (monopolar)"
    ref = rr.get("reference_channel")
    if ch0 == ref:                                               # the reference channel itself is not subtracted
        note = "preserved as recorded" if rr.get("reference_channel_preserved_as_recorded") else "not preserved"
        return f"{ch0} = reference channel, {note}"
    if ch0 in rr.get("channels_rereferenced", []):
        return f"{ch0} − {ref} (re-referenced)"
    return f"{ch0} (monopolar, not re-referenced)"


def process_recording(alf, key):
    """Return (dict to save, summary row) for one recording."""
    raws = {"thermistor": "thermistor", "airflow": "airflow", "lfp": "lfp"}
    # First pass on lengths only (cheap, no data read) so all arrays can share one length N.
    n_100 = None
    x_list, cos_list, sin_list, q_list = [], [], [], []
    f115_list = []                           # 1-15 Hz 100-Hz signals, needed for the pause label
    th_peaks = None                          # thermistor breath peaks (100-Hz sample index), for target_conf
    th_peaks_confirm = None                  # same, with the stricter CONFIRM_PROM_K, for confirming pauses
    ratios = {}                              # quality ratio per sensor (envelope / local median envelope)
    missing = np.zeros(3, dtype=bool)
    med = np.full(3, np.nan)
    scale = np.full(3, np.nan)

    for i, name in enumerate(SENSORS):
        raw = load_sensor(alf, raws[name])
        # A sensor is missing if it's all zeros (nothing recorded) or on the manual list.
        missing[i] = (not raw.any()) or (name == "lfp" and key in LFP_MISSING)
        if missing[i]:
            x_list.append(None); cos_list.append(None); sin_list.append(None); q_list.append(None)
            f115_list.append(None)
            n_100 = len(raw[::10]) if n_100 is None else min(n_100, len(raw[::10]))
            continue

        if name == "thermistor":                 # real breaths seen by the thermistor decide what is a pause
            th_peaks = breath_peaks(raw)
            th_peaks_confirm = th_peaks if CONFIRM_PROM_K == PROM_K else breath_peaks(raw, CONFIRM_PROM_K)
        # INPUT for the model: wide band 0.5-15 Hz, down to 100 Hz, then rescaled.
        inp = to_100hz(bandpass(raw, 0.5, 15))
        # QUALITY is judged on this filtered signal BEFORE rescaling (so size is meaningful).
        q, ratios[name] = quality_flag(inp, return_ratio=True)
        xn, med[i], scale[i] = robust_normalize(inp)
        # TARGET: narrower band 1-15 Hz -> 100 Hz -> phase, stored as cos and sin
        # (cos/sin avoid the jump from +pi to -pi that an angle has).
        f115 = to_100hz(bandpass(raw, 1, 15))
        ph = hilbert_phase(f115)
        f115_list.append(f115)
        x_list.append(xn); cos_list.append(np.cos(ph)); sin_list.append(np.sin(ph)); q_list.append(q)
        n_100 = len(inp) if n_100 is None else min(n_100, len(inp))
        del raw, inp, ph                     # free memory before the next sensor

    # EMG: muscle-activity envelope at 100 Hz (an extra signal, not a model input/target).
    emg = emg_envelope(load_sensor(alf, "emg"))
    n_100 = min(n_100, len(emg))
    # Make movement RELATIVE to this session: divide by the session's median envelope.
    # (EMG column 0 is a different electrode derivation in different sessions, so one absolute
    # threshold across sessions would be meaningless.)
    emg_med = np.median(emg[:n_100])
    emg_rel = emg[:n_100] / emg_med if emg_med > 0 else np.zeros(n_100)
    derivation = emg_derivation(key)

    # PAUSE (airflow decides, thermistor confirms; see ibl.preprocess.pause_label).
    # Needs airflow and thermistor; without them no pause labels are made.
    ai, ti, li = SENSORS.index("airflow"), SENSORS.index("thermistor"), SENSORS.index("lfp")
    pause = np.zeros(n_100, dtype=bool)
    flat_only = np.zeros(n_100, dtype=bool)
    p_start = p_end = np.zeros(0, dtype=int)
    lfp_drop = np.zeros(0, dtype=bool)
    if missing[ai] or missing[ti]:
        print(f"  note: airflow or thermistor missing in {key}: no pause labels")
    else:
        pause, flat_only, p_start, p_end, lfp_drop = pause_label(
            f115_list[ai][:n_100], th_peaks_confirm[th_peaks_confirm < n_100],
            None if missing[li] else f115_list[li][:n_100])

    # Stack the three sensors side by side -> shape (N, 3). Missing sensors stay all-zero / False.
    def stack(lst, dtype):
        out = np.zeros((n_100, 3), dtype=dtype)
        for i, a in enumerate(lst):
            if a is not None:
                out[:, i] = a[:n_100]
        return out

    quality = stack(q_list, bool)            # missing sensor -> all False
    quality[flat_only, ai] = False           # airflow flat while the thermistor still breathes: airflow failed
    cos_a, sin_a = stack(cos_list, np.float32), stack(sin_list, np.float32)
    # TARGET CONFIDENCE: False in 5-s windows where thermistor Hilbert cycles and breath peaks
    # disagree by more than 1 (see ibl.preprocess.target_confidence). No thermistor -> no target.
    if missing[ti]:
        target_conf = np.zeros(n_100, dtype=bool)
    else:
        target_conf = target_confidence(np.arctan2(sin_a[:, ti], cos_a[:, ti]), th_peaks[th_peaks < n_100],
                                        ~pause & quality[:, ti])
    # Finer trust map: one decision per 1-s step, comparing counts in a 3-s window centred on it.
    target_conf_1s = (np.zeros(n_100, dtype=bool) if missing[ti] else
                      target_confidence_centred(np.arctan2(sin_a[:, ti], cos_a[:, ti]), th_peaks[th_peaks < n_100],
                                                ~pause & quality[:, ti]))
    # NOISE TYPE per sample and per target sensor (see ibl.preprocess.sample_noise_types).
    noise_type = sample_noise_types(quality, missing, pause)
    arrays = dict(
        x=stack(x_list, np.float32), cos=cos_a, sin=sin_a, target_conf=target_conf, target_conf_1s=target_conf_1s, noise_type=noise_type,
        quality=quality, missing=missing, pause=pause, airflow_flat_only=flat_only,
        pause_start=p_start, pause_end=p_end, pause_lfp_drop=lfp_drop,
        emg=emg[:n_100].astype(np.float32), emg_rel=emg_rel.astype(np.float32),
        emg_col0_derivation=np.array(derivation), fs=np.float32(100),
        norm_median=med.astype(np.float32), norm_scale=scale.astype(np.float32),
        sensors=np.array(SENSORS),
    )
    row = {"mouse": key.split("/")[0], "session": key.split("/")[1],
           "duration_s": round(n_100 / 100, 1), "duration_h": round(n_100 / 100 / 3600, 2)}
    # Pause statistics (confirmed pauses only; airflow-flat-only stretches are counted separately).
    fe = np.diff(np.r_[0, flat_only.astype(np.int8), 0])
    row["pct_pause"] = round(100 * pause.mean(), 2)
    row["n_pauses"] = len(p_start)
    row["pauses_per_h"] = round(len(p_start) / (n_100 / 100 / 3600), 1)
    row["n_airflow_flat_only"] = int((fe == 1).sum())
    # LFP drop: of the confirmed pauses, how many also had a quiet LFP (extra evidence, not required)?
    row["pct_pauses_lfp_drop"] = round(100 * lfp_drop.mean(), 1) if (len(p_start) and not missing[li]) else np.nan
    # How many pauses sit within +-1 s of bad airflow quality (movement artifact / flat sensor)?
    # "spike" = only the too-big side (ratio > QUAL_HIGH), i.e. movement-like.
    if len(p_start) and not missing[ai]:
        spike = ratios["airflow"][:n_100] > QUAL_HIGH
        near = lambda m: np.mean([m[max(0, s0 - 100): e0 + 100].any() for s0, e0 in zip(p_start, p_end)])
        row["pct_pauses_bad_airflow_pm1s"] = round(100 * near(~quality[:, ai]), 1)
        row["pct_pauses_airflow_spike_pm1s"] = round(100 * near(spike), 1)
    else:
        row["pct_pauses_bad_airflow_pm1s"] = row["pct_pauses_airflow_spike_pm1s"] = np.nan
    row["pct_target_conf"] = round(100 * target_conf.mean(), 1)
    row["pct_target_conf_1s"] = round(100 * target_conf_1s.mean(), 1)
    row["emg_col0_derivation"] = derivation
    for i, name in enumerate(SENSORS):
        row[f"missing_{name}"] = bool(missing[i])
        row[f"pct_ok_{name}"] = round(100 * quality[:, i].mean(), 1)
    return arrays, row


rows = []
t0 = time.time()
for alf in sorted(DATA.glob("M*/*/alf")):
    mouse, session = alf.parent.parent.name, alf.parent.name
    key = f"{mouse}/{session}"
    t1 = time.time()
    arrays, row = process_recording(alf, key)
    np.savez_compressed(OUT / f"{mouse}_{session}.npz", **arrays)   # processed/ only; data/ is never written
    rows.append(row)
    ok = "  ".join(f"{n}={row[f'pct_ok_{n}']:5.1f}%" + ("(missing)" if row[f"missing_{n}"] else "") for n in SENSORS)
    print(f"{key:36s} {row['duration_h']:5.2f} h  OK: {ok}  pause={row['pct_pause']}% ({row['n_pauses']}, flat-only {row['n_airflow_flat_only']}, LFP drop {row['pct_pauses_lfp_drop']}%)  target_conf={row['pct_target_conf']}%  EMG0: {row['emg_col0_derivation']}  [{time.time() - t1:.0f}s]")

pd.DataFrame(rows).to_csv(RES / "preprocess_summary.csv", index=False)
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS reports bytes
print(f"\n{len(rows)} recordings, total {time.time() - t0:.0f}s, peak memory {peak_gb:.1f} GB")
