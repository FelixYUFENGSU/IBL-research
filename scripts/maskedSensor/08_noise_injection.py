"""Noise-injection test: how much do predictions degrade when ONE visible sensor is corrupted?

Purpose: the thermistor is least reliable in naturally noisy stretches, so real noisy data has no
trustworthy answer there. Instead we take CLEAN test windows, where the true phase of the hidden
(target) sensor is known, corrupt a stretch of one of the two visible sensors in a controlled way,
and measure how the predictions get worse. The target itself always stays clean.

Steps
  1. Clean source windows: TEST windows (non-overlapping, every 4 s) where every sample is calm, all
     available sensors have OK quality, there is no pause, and thermistor target_conf_1s is True.
  2. Artifact library: from TRAIN recordings only, real stretches of each sensor where its quality
     flag says "too big" (spikes); normalized 4-s snippets centred on each episode are kept.
  3. For each clean window x target x length L (0.5, 1, 2, 4 s): pick ONE of the two visible sensors
     and a random position (fixed seed), then apply each corruption type to that stretch:
       flatline (set to 0), real_artifact (paste a library snippet of that sensor),
       noise_std1 / noise_std3 (add Gaussian noise), hold (repeat the last value before the stretch).
     plus "clean" = the same case with no corruption (reference).
     The sensor's phase and quality flag are RECOMPUTED on the corrupted signal with the pipeline's own
     functions (so the flag may or may not catch the damage, as it would in real use). They are computed
     on the corrupted window plus 15 s of real context on each side, so the filters / 60-s reference
     behave as in the real stream.
  4. Everything is saved to processed/injection_test.npz.
  5. The no-ML baseline (src/ibl/baseline.py, same as 07) is scored with
     ibl.injection.evaluate_injection(predict_fn); later models can use the same function.
     Results: results/masked_model/injection_baseline.csv and injection_baseline.png.

Run from the repo root:  uv run python scripts/maskedSensor/08_noise_injection.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ibl.baseline import learn_offsets, make_predict_fn
from ibl.injection import INJECTION_PATH, evaluate_injection
from ibl.preprocess import QUAL_HIGH, bandpass, hilbert_phase, quality_flag

ROOT = Path(__file__).resolve().parents[2]
PROC, RES = ROOT / "processed", ROOT / "results" / "masked_model"
FS, WIN = 100, 400
SEED = 0
MAX_WINDOWS = 600                                  # random subset of the clean windows (keeps the run to a few minutes)
LENGTHS_S = [0.5, 1, 2, 4]
TYPES = ["clean", "flatline", "real_artifact", "noise_std1", "noise_std3", "hold"]
CONTEXT = 15 * FS                                  # real signal kept on each side of a window (15 s)
rng = np.random.default_rng(SEED)
splits = json.load(open(PROC / "splits.json"))
t_start = time.time()

# ---------- 2. Artifact library (TRAIN recordings only) ----------
# "Too big" = the quality flag's envelope ratio is above QUAL_HIGH (spikes). Episodes closer than 1 s are
# merged; a 4-s snippet of the normalized signal centred on each episode is stored.
library = {s: [] for s in range(3)}
for rec in splits["train"]:
    d = np.load(PROC / f"{rec.replace('/', '_')}.npz")
    for s in range(3):
        if d["missing"][s]:
            continue
        x = d["x"][:, s].astype(np.float64)
        _, ratio = quality_flag(x, return_ratio=True)
        big = ratio > QUAL_HIGH
        edges = np.diff(np.r_[0, big.astype(int), 0])
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        eps = []                                   # merge episodes separated by < 1 s
        for a, b in zip(starts, ends):
            if eps and a - eps[-1][1] < FS:
                eps[-1][1] = b
            else:
                eps.append([a, b])
        for a, b in eps:
            c = (a + b) // 2
            if b - a >= 10 and WIN // 2 <= c < len(x) - WIN // 2:     # at least 0.1 s long, snippet fits
                library[s].append(x[c - WIN // 2: c + WIN // 2])
for s in range(3):
    arr = np.array(library[s], dtype=np.float32)
    keep = rng.permutation(len(arr))[:2000]        # cap the library size
    library[s] = arr[keep]
print("artifact library (snippets per sensor):", {["thermistor", "airflow", "lfp"][s]: len(library[s]) for s in range(3)})
np.savez(PROC / "artifact_library.npz", **{f"sensor{s}": library[s] for s in range(3)})

# ---------- 1. Clean source windows (TEST) ----------
w = np.load(PROC / "windows_test.npz")
keep = w["start_s"] % 4 == 0                       # non-overlapping windows
g = lambda k: w[k][keep]
miss = g("missing")
ok_quality = (g("quality") | miss[:, None, :]).all(axis=(1, 2))              # every available sensor OK all window
calm = (g("noise_type") == 0).all(axis=(1, 2))
clean = ok_quality & calm & ~g("pause").any(axis=1) & g("target_conf_1s").all(axis=1)
clean_idx = np.where(clean)[0]
clean_idx = np.sort(rng.permutation(clean_idx)[:MAX_WINDOWS])
print(f"clean test windows: {clean.sum()} -> using {len(clean_idx)}")
bank = {k: g(k)[clean_idx] for k in ("x", "cos", "sin", "quality", "missing")}
bank_rec = w["recordings"][g("rec_id")[clean_idx]]
bank_start = (g("start_s")[clean_idx] * FS).astype(int)                      # first sample of each window in its recording

# ---------- 3. Corrupt ----------
rec_cache = {}


def recording_x(rec):
    if rec not in rec_cache:
        rec_cache.clear()                          # one recording in memory at a time
        rec_cache[rec] = np.load(PROC / f"{rec.replace('/', '_')}.npz")["x"].astype(np.float64)
    return rec_cache[rec]


def window_phase_quality(ctx, w0):
    """Phase (cos, sin) and quality flag of the window that starts at w0 inside the context `ctx`."""
    ph = hilbert_phase(bandpass(ctx, 1, 15, fs=FS))[w0: w0 + WIN]
    q = quality_flag(ctx)[w0: w0 + WIN]
    return np.cos(ph), np.sin(ph), q


def corrupt(ctx, st, Ls, typ, sensor):
    """Return a corrupted copy of the context: samples [st, st+Ls) damaged in the way `typ` says."""
    c = ctx.copy()
    if typ == "flatline":
        c[st: st + Ls] = 0                                              # dead sensor
    elif typ == "real_artifact":
        snip = library[sensor][rng.integers(len(library[sensor]))]      # a real spike episode from TRAIN
        lo = (WIN - Ls) // 2                                            # central Ls samples of the snippet
        c[st: st + Ls] = snip[lo: lo + Ls]
    elif typ in ("noise_std1", "noise_std3"):
        c[st: st + Ls] += rng.normal(0, 1 if typ == "noise_std1" else 3, Ls)   # random noise added on top
    elif typ == "hold":
        c[st: st + Ls] = c[max(st - 1, 0)]                              # frozen sensor: last value repeated
    return np.clip(c, -10, 10)                                          # the pipeline clips at +-10


cases = {k: [] for k in ("bank_idx", "target", "sensor", "type", "L", "pos", "stretch", "x_c", "cos_c", "sin_c", "q_c")}
for bi in range(len(clean_idx)):
    X = recording_x(bank_rec[bi])
    a = int(bank_start[bi])
    c0, c1 = max(0, a - CONTEXT), min(len(X), a + WIN + CONTEXT)
    w0 = a - c0
    for t in range(3):
        visible = [s for s in range(3) if s != t and not bank["missing"][bi][s]]
        if not visible:
            continue
        s = int(rng.choice(visible))                                    # ONE of the visible sensors
        ctx = X[c0:c1, s]
        for L_s in LENGTHS_S:
            Ls = int(L_s * FS)
            pos = int(rng.integers(0, WIN - Ls + 1))                    # random stretch inside the window
            stretch = np.zeros(WIN, bool); stretch[pos: pos + Ls] = True
            for ti, typ in enumerate(TYPES):
                cc = ctx if typ == "clean" else corrupt(ctx, w0 + pos, Ls, typ, s)
                cos_c, sin_c, q_c = window_phase_quality(cc, w0)
                cases["bank_idx"].append(bi); cases["target"].append(t); cases["sensor"].append(s)
                cases["type"].append(ti); cases["L"].append(Ls); cases["pos"].append(pos)
                cases["stretch"].append(stretch)
                cases["x_c"].append(cc[w0: w0 + WIN].astype(np.float32))
                cases["cos_c"].append(cos_c.astype(np.float32)); cases["sin_c"].append(sin_c.astype(np.float32))
                cases["q_c"].append(q_c)
    if bi % 100 == 0:
        print(f"  window {bi}/{len(clean_idx)}  ({time.time() - t_start:.0f}s)", flush=True)

# ---------- 4. Save ----------
dt = {"bank_idx": np.int32, "target": np.int8, "sensor": np.int8, "type": np.int8, "L": np.int16, "pos": np.int16}
out = {k: np.array(v, dtype=dt.get(k)) for k, v in cases.items()}
np.savez(INJECTION_PATH, **out, **{f"bank_{k}": v for k, v in bank.items()},
         bank_start=bank_start, bank_rec=bank_rec, type_names=np.array(TYPES))
print(f"saved {INJECTION_PATH}: {len(out['target'])} cases from {len(clean_idx)} windows ({time.time() - t_start:.0f}s)")

# ---------- 5. Score the baseline and plot tolerance curves ----------
offset = learn_offsets(PROC, splits["train"])
df = evaluate_injection(make_predict_fn(offset))
df.to_csv(RES / "injection_baseline.csv", index=False)
print(df[(df.region == "stretch") & (df.recording == "ALL")].pivot_table(index=["target", "type"], columns="L_s", values="median_abs_err_deg").round(1).to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
colors = dict(zip(TYPES[1:], ["tab:red", "tab:orange", "tab:blue", "tab:purple", "tab:green"]))
for r, region in enumerate(["stretch", "window"]):
    for c, target in enumerate(["thermistor", "airflow", "lfp"]):
        ax = axes[r, c]
        sub = df[(df.target == target) & (df.region == region) & (df.recording == "ALL")]
        for typ in TYPES[1:]:
            d_ = sub[sub.type == typ].sort_values("L_s")
            ax.plot(d_.L_s, d_.median_abs_err_deg, "o-", color=colors[typ], label=typ)
        d_ = sub[sub.type == "clean"].sort_values("L_s")
        ax.plot(d_.L_s, d_.median_abs_err_deg, "k--", label="clean (no corruption)")
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(LENGTHS_S); ax.set_xticklabels(LENGTHS_S)
        ax.set_title(f"target: {target}  ({'inside corrupted stretch' if region == 'stretch' else 'whole 4-s window'})", fontsize=10)
        ax.set_xlabel("corrupted length L (s)"); ax.set_ylabel("median abs phase error (deg)")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Baseline tolerance to corruption of one visible sensor (clean test windows; lower is better)")
fig.tight_layout()
fig.savefig(RES / "injection_baseline.png", dpi=100)
print("saved", RES / "injection_baseline.png")
