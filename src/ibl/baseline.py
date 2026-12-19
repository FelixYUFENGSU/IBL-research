"""The no-ML baseline: predict a masked sensor's phase from the other sensors' phases.

Plain-words idea: when breathing is clean, all sensors turn together but with a roughly fixed
offset. Learn that offset on TRAIN recordings; then predict the hidden sensor by shifting each
visible sensor's phase by its offset and averaging the results as arrows on a circle.
Shared by scripts/maskedSensor/07_baseline.py and 08_noise_injection.py.
"""
import json
from pathlib import Path

import numpy as np


def learn_offsets(proc_dir, train_recordings):
    """Phase offsets offset[source, target] (radians) = circular mean of (target - source) on TRAIN.

    Phase is a unit arrow z = cos + i*sin. z_target * conj(z_source) has the phase DIFFERENCE as its
    angle; summing these arrows over all valid samples and taking the angle of the sum is the
    circular mean (a plain average of angles would break at +-180 degrees). Valid = both sensors
    quality OK and not in a pause.
    """
    acc = np.zeros((3, 3), dtype=complex)
    for rec in train_recordings:
        d = np.load(Path(proc_dir) / f"{rec.replace('/', '_')}.npz")
        z = d["cos"].astype(np.float64) + 1j * d["sin"].astype(np.float64)       # (N, 3)
        ok = d["quality"] & ~d["pause"][:, None]
        for s in range(3):
            for t in range(3):
                if s == t or d["missing"][s] or d["missing"][t]:
                    continue
                both = ok[:, s] & ok[:, t]
                acc[s, t] += np.sum(z[both, t] * np.conj(z[both, s]))
    return np.angle(acc)


def predict_phase(offset, z, quality, missing, target):
    """Predict the phase of sensor `target` for windows z (n, T, 3) complex arrows.

    Each OTHER sensor that is available and has OK quality at a sample votes with its phase shifted by
    the learned offset; votes are averaged as arrows. Returns (predicted angle (n, T), number of
    votes (n, T)); where nobody votes the prediction is meaningless and `n_votes` is 0.
    """
    vote = np.zeros(z.shape[:2], dtype=complex)
    n_votes = np.zeros(z.shape[:2], dtype=int)
    for s in range(3):
        if s == target:
            continue
        usable = quality[:, :, s] & ~missing[:, s][:, None]
        vote += np.where(usable, z[:, :, s] * np.exp(1j * offset[s, target]), 0)
        n_votes += usable
    return np.angle(vote), n_votes


def make_predict_fn(offset):
    """Wrap the baseline as predict_fn(batch) -> (B, T) predicted angles (NaN where no sensor votes).

    `batch` is the dict built by ibl.injection.build_batch (x, cos, sin, quality, missing, target).
    """
    def predict_fn(batch):
        z = batch["cos"].astype(np.float64) + 1j * batch["sin"].astype(np.float64)
        pred = np.full(z.shape[:2], np.nan)
        for t in range(3):
            sel = batch["target"] == t
            if sel.any():
                p, nv = predict_phase(offset, z[sel], batch["quality"][sel], batch["missing"][sel], t)
                p[nv == 0] = np.nan
                pred[sel] = p
        return pred
    return predict_fn


# ======================= rate-dependent offsets (07b) =======================
RATE_EDGES = np.array([2.0, 3.0, 4.0, 6.0])      # Hz; bins: <2, 2-3, 3-4, 4-6, >6
N_RATE_BINS = len(RATE_EDGES) + 1


def local_rate(z, fs=100, span_s=2):
    """Local breathing rate (Hz) from a phase signal: slope of the UNWRAPPED phase over ~2 s.

    z: complex unit arrows (..., T) of ONE sensor. Per-sample phase steps are summed (this is the
    unwrapped phase), and the rate at each sample is the phase gained over the 2-s window centred on it,
    divided by 2*pi and by the window length. Near the ends of the array the window is shortened (still
    centred as far as possible), so rates there are noisier.
    """
    T = z.shape[-1]
    dphi = np.angle(z[..., 1:] * np.conj(z[..., :-1]))                     # phase step between neighbouring samples
    cum = np.concatenate([np.zeros(z.shape[:-1] + (1,)), np.cumsum(dphi, axis=-1)], axis=-1)   # unwrapped phase
    half = int(span_s * fs / 2)
    t = np.arange(T)
    lo, hi = np.clip(t - half, 0, T - 1), np.clip(t + half, 0, T - 1)
    return (cum[..., hi] - cum[..., lo]) / (2 * np.pi * np.maximum(hi - lo, 1) / fs)


def rate_bin(rate):
    """Bin index 0..4 for a rate in Hz (negative / garbage rates fall in the lowest bin)."""
    return np.digitize(rate, RATE_EDGES)


def learn_offsets_by_rate(proc_dir, train_recordings, min_samples=2000):
    """Like learn_offsets, but one offset per source rate bin: offset[source, target, bin] (radians).

    The rate comes from the SOURCE sensor's own phase speed (see local_rate). Bins with fewer than
    `min_samples` valid samples fall back to the overall offset. Also returns the sample counts.
    """
    overall = learn_offsets(proc_dir, train_recordings)
    acc = np.zeros((3, 3, N_RATE_BINS), dtype=complex)
    count = np.zeros((3, 3, N_RATE_BINS), dtype=int)
    for rec in train_recordings:
        d = np.load(Path(proc_dir) / f"{rec.replace('/', '_')}.npz")
        z = d["cos"].astype(np.float64) + 1j * d["sin"].astype(np.float64)
        ok = d["quality"] & ~d["pause"][:, None]
        bins = [None if d["missing"][s] else rate_bin(local_rate(z[:, s])) for s in range(3)]
        for s in range(3):
            for t in range(3):
                if s == t or d["missing"][s] or d["missing"][t]:
                    continue
                both = ok[:, s] & ok[:, t]
                prod = z[:, t] * np.conj(z[:, s])
                for b in range(N_RATE_BINS):
                    m = both & (bins[s] == b)
                    acc[s, t, b] += prod[m].sum()
                    count[s, t, b] += m.sum()
    off = np.where(count >= min_samples, np.angle(acc), overall[:, :, None])
    return off, count


def predict_phase_rate(offset_rate, z, quality, missing, target):
    """Like predict_phase, but each source's offset is picked by that source's CURRENT rate bin."""
    vote = np.zeros(z.shape[:2], dtype=complex)
    n_votes = np.zeros(z.shape[:2], dtype=int)
    for s in range(3):
        if s == target:
            continue
        usable = quality[:, :, s] & ~missing[:, s][:, None]
        off = offset_rate[s, target][rate_bin(local_rate(z[:, :, s]))]      # (n, T): offset by current rate
        vote += np.where(usable, z[:, :, s] * np.exp(1j * off), 0)
        n_votes += usable
    return np.angle(vote), n_votes


def _wrap_predict(fn):
    """Turn fn(z, quality, missing, target) -> (angles, n_votes) into predict_fn(batch)."""
    def predict_fn(batch):
        z = batch["cos"].astype(np.float64) + 1j * batch["sin"].astype(np.float64)
        pred = np.full(z.shape[:2], np.nan)
        for t in range(3):
            sel = batch["target"] == t
            if sel.any():
                p, nv = fn(z[sel], batch["quality"][sel], batch["missing"][sel], t)
                p[nv == 0] = np.nan
                pred[sel] = p
        return pred
    return predict_fn


def make_rate_predict_fn(offset_rate):
    """predict_fn(batch) for the rate-dependent baseline."""
    return _wrap_predict(lambda z, q, m, t: predict_phase_rate(offset_rate, z, q, m, t))


def make_oracle_predict_fn(offset):
    """"Oracle (perfect detection)": the fixed-lag baseline that knows EXACTLY which samples are corrupted.

    Only usable inside evaluate_injection: it ignores the corrupted sensor on exactly the corrupted-stretch
    samples (the true mask from the injection file, NOT the quality flag). It shows the best a model
    could do with the same fixed-lag idea if it detected every corruption perfectly.
    """
    base = make_predict_fn(offset)

    def predict_fn(batch):
        q = batch["quality"].copy()
        ar, s = np.arange(len(q)), batch["corrupt_sensor"]
        q[ar, :, s] = q[ar, :, s] & ~batch["corrupt_mask"]
        return base({**batch, "quality": q})
    return predict_fn
