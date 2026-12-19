import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Breathing rate per sensor: counting individual breaths

    **Setting.** Each recording has three breathing sensors, all sampled at 1000 Hz on one clock:
    **thermistor**, **airflow**, and **LFP** (column 0 of `_cavelli_lfp.signal.npy`, the most
    anterior electrode). We analyse every recording matching `data/M*/*/alf` (read-only: nothing
    under `data/` is ever written).

    **Puzzle.** On session `M1/2026-06-18_16-25-09_000` the Hilbert phase advanced about
    **1.8 cycles/s (thermistor)**, **2.7 (LFP)** and **3.2 (airflow)**, while awake mice usually
    breathe about **3-5 Hz** at rest. Phase speed is an indirect estimate, so here we do the direct
    thing: **detect each breath and count them**.

    | | Explanation | What we would see |
    |---|---|---|
    | **A** | The thermistor **misses** breaths | thermistor counts fewer than airflow ≈ LFP in the same windows, especially when breathing is fast |
    | **B** | Airflow **over-counts** | airflow counts more than thermistor ≈ LFP; the extra peaks are small |
    | **C** | The mouse **really breathes slowly** | all three sensors agree on a slow rate |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. My predictions (written before running)

    Fill these in *before* you look at the results, so they can actually be wrong.

    - Overall breaths/s for thermistor / LFP / airflow on `_000`: thermistor ≈ 2.2, LFP ≈ 3.4, airflow ≈ 5.0 breaths/s after seeing smoke test
    - Do I expect the answer to differ between mice: No
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Imports and helpers

    **What:** load libraries, find the recordings, define `bandpass`.
    **Why:** breath detection works on a *cleaned* signal. Slow drift (< 0.5 Hz) and fast noise
    (> 15 Hz) would both create fake peaks.

    The filter is the same as in the PLV analysis: a 3rd-order Butterworth band-pass applied with
    `filtfilt`. `filtfilt` runs the filter **forward and then backward** in time. The forward pass
    delays the signal by some amount $\tau(f)$ and the backward pass advances it by the same amount,
    so the net **time shift is zero**. This matters here because we compare *when* breaths happen
    across sensors; a filter that delayed each sensor differently would shift their peaks.
    The price is that the filter's effect is applied twice, so the effective roll-off is steeper.
    """)
    return


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import signal

    FS = 1000  # sampling rate (Hz), identical for all sensors
    ROOT = Path(__file__).resolve().parents[2]
    DATA = ROOT / "data"
    OUT = ROOT / "results" / "breathing_rate"  # the only place this notebook writes

    # Every recording: data/<mouse>/<session>/alf
    recordings = sorted(DATA.glob("M*/*/alf"))
    # Short readable name, e.g. "M1/2026-06-18_16-25-09_000"
    rec_name = {alf: f"{alf.parent.parent.name}/{alf.parent.name}" for alf in recordings}
    SENSORS = ["thermistor", "airflow", "lfp"]
    return (
        DATA,
        FS,
        OUT,
        SENSORS,
        mo,
        np,
        pd,
        plt,
        rec_name,
        recordings,
        signal,
    )


@app.cell
def _(FS, np, signal):
    def bandpass(x, lo, hi, order=3):
        # Zero-phase band-pass: filtfilt = forward pass + backward pass
        b, a = signal.butter(order, [lo, hi], btype="band", fs=FS)
        return signal.filtfilt(b, a, x)


    def load_signal(alf, sensor):
        # mmap_mode="r": the file is not read into RAM until we touch it.
        x = np.load(alf / f"_cavelli_{sensor}.signal.npy", mmap_mode="r")
        if sensor == "lfp":
            x = x[:, 0]  # column 0 = most anterior electrode
        return np.asarray(x, dtype=np.float64)  # one signal at a time, as float64

    return bandpass, load_signal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Parameters

    Every detection choice lives in the next cell, so you can see (and change) all of them in one
    place. Reasons for each:

    - **`DETECT_BAND = (0.5, 15)` Hz.** The PLV analysis used 1-15 Hz. A band-pass has a gradual edge:
      a 1 Hz cut-off already *attenuates* signals at 1-1.5 Hz. If the thermistor truly sees slow
      breaths around 1-1.5 Hz, a 1 Hz edge would weaken exactly those breaths and we would blame the
      sensor for the filter's fault. Starting at 0.5 Hz keeps them intact. The 15 Hz top removes
      noise above the fastest plausible mouse breathing.
    - **`MIN_GAP_S = 0.07` s.** Mice do not breathe faster than about 14 Hz, so two real breaths
      are at least $1/14 \approx 0.07$ s apart. Any closer pair of peaks must contain a spurious one.
    - **`PROM_K = 0.5`.** A peak only counts if its **prominence** is at least `PROM_K` times the
      **local scale** (see section 5). Lower values accept smaller bumps (more breaths, more noise).
    - **`SCALE_WIN_S = 10` s.** Window over which the local scale is measured.
    - **`WIN_S = 5` s.** Same window length as the PLV analysis, so results are comparable.
    """)
    return


@app.cell
def _():
    DETECT_BAND = (0.5, 15)  # Hz, band-pass used before detection
    MIN_GAP_S = 0.07         # s, minimum time between two breaths
    PROM_K = 0.5             # peak prominence must be >= PROM_K * local scale
    SCALE_WIN_S = 10         # s, block length for the local scale (MAD)
    WIN_S = 5                # s, window length for per-window counts
    return DETECT_BAND, MIN_GAP_S, PROM_K, SCALE_WIN_S, WIN_S


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The breath detector

    **What:** `detect_breaths(x_filtered)` returns the *sample index* of every detected breath.

    **Step 1: peaks.** A breath is a peak (local maximum) of the filtered signal. We use
    `scipy.signal.find_peaks`.

    **Step 2: prominence.** The *prominence* of a peak says how much it stands out from its
    surroundings: go left and right from the peak until you reach a higher point (or the window
    edge); on each side note the lowest valley passed; the prominence is the peak height minus the
    *higher* of those two valleys.

    $$
    \text{prominence}(p) = x[p] - \max\big(\,\min_{\text{left}} x,\ \min_{\text{right}} x\,\big)
    $$

    A tiny wiggle riding on top of a big breath has small prominence even if its height is large.
    We search only $\pm 2$ s around each peak (`wlen`) so the computation stays fast on 3-hour signals.

    **Step 3: a local threshold.** We keep a peak only if

    $$
    \text{prominence}(p) \;\ge\; \text{PROM\_K} \times \text{scale}(p)
    $$

    where $\text{scale}(p)$ is the **median absolute deviation** (MAD) of the filtered signal around
    the time of the peak:

    $$
    \mathrm{MAD}(x) = \operatorname{median}\big(\,|x_i - \operatorname{median}(x)|\,\big)
    $$

    Why *local*? Signal amplitude drifts over hours (sensor contact, mouse position, arousal). A
    single threshold that suits the first hour would drop real breaths later or accept noise earlier.
    Why MAD? It is a robust "typical size" that a few large artefacts cannot inflate. We compute the
    MAD in consecutive 10 s blocks and interpolate between block centres, which is a cheap
    approximation of a rolling MAD.

    **Step 4: minimum gap.** `distance` = `MIN_GAP_S` × fs samples. If two peaks are closer than that,
    `find_peaks` keeps the taller one.

    **Peaks vs troughs.** Each breath cycle has exactly one maximum and one minimum, so counting
    peaks or troughs gives the same number of breaths. Whether "up" means inhale or exhale depends on
    the sensor's polarity, but that does not change the *count*, so we never need to know it.
    """)
    return


@app.cell
def _(FS, MIN_GAP_S, PROM_K, SCALE_WIN_S, np, signal):
    def local_scale(x, block_s=SCALE_WIN_S):
        # MAD in consecutive blocks of block_s seconds, linearly interpolated to one value per sample.
        B = int(block_s * FS)
        starts = np.arange(0, len(x), B)
        centers, mads = [], []
        for s in starts:
            seg = x[s:s + B]
            mads.append(np.median(np.abs(seg - np.median(seg))))
            centers.append(s + len(seg) / 2)
        return np.interp(np.arange(len(x)), centers, mads)


    def detect_breaths(x_filtered, prom_k=PROM_K, min_gap_s=MIN_GAP_S, scale=None):
        """Return sample indices of detected breaths (peaks of x_filtered)."""
        if scale is None:
            scale = local_scale(x_filtered)
        peaks, props = signal.find_peaks(
            x_filtered,
            distance=int(min_gap_s * FS),  # peaks at least min_gap_s apart
            prominence=0,                  # compute prominence for every peak, filter below
            wlen=2 * FS,                   # look +-1 s around each peak (2 s window)
        )
        keep = props["prominences"] >= prom_k * scale[peaks]
        return peaks[keep]

    return detect_breaths, local_scale


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Interactive check on session `_000`

    **What:** run the detector on `M1/2026-06-18_16-25-09_000` (about 400 s) and draw the detected
    breaths as dots on the filtered signal. Left column: a **clean** window (295-300 s). Right
    column: a **messy** window (90-95 s).

    **Why:** the parameters in section 4 are justified only if the dots land on real breaths.
    Use the sliders to see what happens when the threshold is too lax (noise counted) or too strict
    (breaths missed). The sliders only affect this section; to change the analysis in sections
    8-10, edit the values in the parameters cell.
    """)
    return


@app.cell
def _(DATA, DETECT_BAND, SENSORS, bandpass, load_signal, mo):
    # Load and filter the three sensors of session _000 once (the sliders do not change this part).
    demo_alf = DATA / "M1" / "2026-06-18_16-25-09_000" / "alf"
    with mo.status.spinner(title="Loading session _000"):
        demo_filt = {s: bandpass(load_signal(demo_alf, s), *DETECT_BAND) for s in SENSORS}
    return (demo_filt,)


@app.cell
def _(MIN_GAP_S, PROM_K, mo):
    prom_slider = mo.ui.slider(0.1, 1.5, step=0.05, value=PROM_K, label="PROM_K", show_value=True)
    gap_slider = mo.ui.slider(0.03, 0.2, step=0.01, value=MIN_GAP_S, label="MIN_GAP_S (s)", show_value=True)
    mo.hstack([prom_slider, gap_slider], justify="start", gap=2)
    return gap_slider, prom_slider


@app.cell
def _(
    FS,
    SENSORS,
    WIN_S,
    demo_filt,
    detect_breaths,
    gap_slider,
    mo,
    np,
    plt,
    prom_slider,
):
    # Detect on the whole 400 s (the local scale needs the full signal), then show two windows.
    demo_peaks = {
        s: detect_breaths(demo_filt[s], prom_k=prom_slider.value, min_gap_s=gap_slider.value)
        for s in SENSORS
    }
    _windows = [("clean", 295), ("messy", 90)]

    _fig, _axes = plt.subplots(3, 2, figsize=(11, 7), sharex="col")
    for _i, _s in enumerate(SENSORS):
        for _j, (_label, _t0) in enumerate(_windows):
            _ax = _axes[_i, _j]
            _sl = slice(_t0 * FS, (_t0 + WIN_S) * FS)
            _t = np.arange(_sl.start, _sl.stop) / FS
            _ax.plot(_t, demo_filt[_s][_sl], lw=0.8)
            _p = demo_peaks[_s]
            _p = _p[(_p >= _sl.start) & (_p < _sl.stop)]
            _ax.plot(_p / FS, demo_filt[_s][_p], "o", color="C3", ms=5)
            _ax.set_title(f"{_s}, {_label} window: {len(_p)} breaths = {len(_p) / WIN_S:.1f}/s", fontsize=9)
    _axes[-1, 0].set_xlabel("time (s)")
    _axes[-1, 1].set_xlabel("time (s)")
    _fig.tight_layout()

    mo.vstack([
        mo.md(r"""
        **Look at it:** Do the dots sit on real breaths? Any obvious breaths missed? Any noise counted?
        (Red dots = detected breaths. Vertical scales differ per panel on purpose: sensors have
        different units.)
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. From breath times to rates

    Suppose a sensor has detected breaths at times $t_1 < t_2 < \dots < t_N$ (seconds).

    **Inter-breath interval (IBI):**

    $$
    \mathrm{IBI}_i = t_{i+1} - t_i
    $$

    **Instantaneous rate** (breaths per second, i.e. Hz):

    $$
    r_i = \frac{1}{\mathrm{IBI}_i}
    $$

    **Overall rate:** $\;\bar r = N / T\;$ with $T$ the recording duration in seconds.

    **Summary with median and IQR, not mean.** One *missed* breath makes an interval twice as long
    (the rate drops to half); one *extra* noise peak splits an interval into two short ones (rates
    far too high). Both errors produce outliers in $r_i$. The **median** is the middle value, and the
    **interquartile range**

    $$
    \mathrm{IQR} = Q_{75} - Q_{25}
    $$

    is the spread of the middle half of the values. Neither moves when a few percent of the
    intervals are wrong, whereas the mean (and standard deviation) can be pulled around by a single
    bad interval.

    We also report the **% of breaths with $r_i > 5$ Hz** (sniffing range): a quick view of how much
    time is spent breathing very fast, or how much noise is being counted.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. All sessions

    **What:** for each recording and sensor, detect breaths and compute number of breaths, median
    rate, IQR, % of breaths with rate $> 5$ Hz, and overall breaths/s ($N/T$).

    **How (memory):** sessions are up to 3.5 h at 1000 Hz, about 12.6 million samples per signal. We
    process **one session and one sensor at a time**, keep only the detected breath *times* (a few
    thousand numbers), and let the full signal be garbage-collected before the next one.

    To avoid filtering the same signal again and again, each sensor is filtered once and then
    detected with *every* parameter pair needed here and in section 10. Click the button to run;
    sections 8, 9 and 10 all use this one run.
    """)
    return


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="Run all sessions (slow)")
    run_btn
    return (run_btn,)


@app.cell
def _(
    DETECT_BAND,
    MIN_GAP_S,
    PROM_K,
    SENSORS,
    bandpass,
    detect_breaths,
    load_signal,
    local_scale,
    mo,
    rec_name,
    recordings,
    run_btn,
):
    mo.stop(not run_btn.value, mo.md("*Waiting for the run button above.*"))

    # Parameter pairs to detect with: the main one plus the sensitivity grid of section 10.
    SENS_K = [0.3, 0.5, 0.8]
    SENS_G = [0.05, 0.07, 0.1]
    MAIN = (PROM_K, MIN_GAP_S)
    combos = sorted({(k, g) for k in SENS_K for g in SENS_G} | {MAIN})


    def peaks_one_sensor(alf, sensor):
        # Load -> filter -> scale once, then detect for every parameter pair. Returns times in s.
        xf = bandpass(load_signal(alf, sensor), *DETECT_BAND)
        scale = local_scale(xf)
        out = {(sensor, k, g): detect_breaths(xf, k, g, scale) / 1000 for k, g in combos}
        return out, len(xf) / 1000  # (peak times in s, duration in s)


    store = {}  # name -> {"duration": s, "peaks": {(sensor, k, g): array of times in s}}
    for _alf in mo.status.progress_bar(recordings, title="Detecting breaths"):
        _peaks, _dur = {}, []
        for _s in SENSORS:
            _p, _d = peaks_one_sensor(_alf, _s)
            _peaks.update(_p)
            _dur.append(_d)
        store[rec_name[_alf]] = {"duration": min(_dur), "peaks": _peaks}  # shortest sensor = common span
    return MAIN, SENS_G, SENS_K, combos, store


@app.cell
def _(MAIN, OUT, SENSORS, mo, np, pd, store):
    _rows = []
    for _name, _rec in store.items():
        for _s in SENSORS:
            _t = _rec["peaks"][(_s, *MAIN)]
            _r = 1 / np.diff(_t) if len(_t) > 1 else np.array([])  # instantaneous rates (Hz)
            _q25, _med, _q75 = np.percentile(_r, [25, 50, 75]) if len(_r) else (np.nan,) * 3
            _rows.append({
                "recording": _name,
                "sensor": _s,
                "n_breaths": len(_t),
                "median_rate_hz": _med,
                "q25": _q25,
                "q75": _q75,
                "iqr": _q75 - _q25,
                "pct_over_5hz": 100 * np.mean(_r > 5) if len(_r) else np.nan,
                "breaths_per_s": len(_t) / _rec["duration"],
                "duration_s": _rec["duration"],
            })
    rates = pd.DataFrame(_rows).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    rates.to_csv(OUT / "rates_per_session.csv", index=False)
    mo.vstack([
        mo.md(f"Saved `{OUT / 'rates_per_session.csv'}`. `breaths_per_s` = total breaths / duration; "
              "`median_rate_hz` is the median of $1/\\mathrm{IBI}$."),
        mo.ui.table(rates, selection=None, page_size=30),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. The key test: counts in the same moments

    **What:** cut each recording into non-overlapping 5 s windows and count each sensor's breaths in
    every window: $n_{th}, n_{af}, n_{lfp}$.

    **Why:** overall rates can differ because the sensors were compared at different moments or
    because of a few bad stretches. Comparing counts **window by window** puts all three sensors on
    exactly the same stretch of behaviour. A window of 5 s at 4 Hz holds about 20 breaths, so the
    count resolution is about 5 %.

    For each recording we report:

    - median ratio $n_{th}/n_{af}$ and $n_{lfp}/n_{af}$ (windows with $n_{af}=0$ skipped),
    - the **% of windows where the thermistor has fewer breaths than *both* others**.

    **How to read the plots (below the table):**

    1. *Scatter of $n_{th}$ vs $n_{af}$* with the $y=x$ line.
       Points on the line: the sensors agree. Points **below** the line: the thermistor counts fewer
       breaths than airflow (**A**, or airflow over-counting, **B**). A cloud on the line but at low
       counts (e.g. everything around 10 per 5 s = 2 Hz): the sensors agree and the mouse is slow (**C**).
    2. *Ratio $n_{th}/n_{af}$ against the airflow rate in that window.* A flat line near 1 means the
       sensors agree at every speed. A ratio that **falls as airflow rate rises** is the signature of
       **A**: the thermistor cannot keep up with fast breathing (it is a slow thermal sensor).
       A ratio that sits below 1 at *all* speeds hints at **B** instead, so then check the LFP:
       if LFP matches the thermistor, the airflow is the odd one out.

    The three-way picture: A is "th < af ≈ lfp", B is "af > th ≈ lfp", C is "all equal and slow".
    """)
    return


@app.cell
def _(MAIN, SENSORS, WIN_S, np, store):
    # Per-window breath counts: win[name][sensor] = array with one count per 5 s window.
    win = {}
    for _name, _rec in store.items():
        _n_win = int(_rec["duration"] // WIN_S)
        _edges = np.arange(_n_win + 1) * WIN_S  # window boundaries in seconds
        win[_name] = {
            _s: np.histogram(_rec["peaks"][(_s, *MAIN)], bins=_edges)[0] for _s in SENSORS
        }
    return (win,)


@app.cell
def _(OUT, WIN_S, mo, np, pd, win):
    _rows = []
    for _name, _c in win.items():
        _th, _af, _lf = _c["thermistor"], _c["airflow"], _c["lfp"]
        _ok = _af > 0  # ratios need a non-zero airflow count
        _rows.append({
            "recording": _name,
            "n_windows": len(_af),
            "median_airflow_rate_hz": np.median(_af) / WIN_S,
            "median_ratio_th_af": np.median(_th[_ok] / _af[_ok]),
            "median_ratio_lfp_af": np.median(_lf[_ok] / _af[_ok]),
            "pct_th_fewer_than_both": 100 * np.mean((_th < _af) & (_th < _lf)),
        })
    window_summary = pd.DataFrame(_rows).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    window_summary.to_csv(OUT / "window_counts_summary.csv", index=False)
    mo.vstack([
        mo.md(f"Saved `{OUT / 'window_counts_summary.csv'}`."),
        mo.ui.table(window_summary, selection=None, page_size=30),
    ])
    return


@app.cell
def _(WIN_S, mo, np, plt, win):
    _n = len(win)
    _ncol = 5
    _nrow = int(np.ceil(_n / _ncol))

    # Plot 1: thermistor count vs airflow count, with the y = x line
    _f1, _ax1 = plt.subplots(_nrow, _ncol, figsize=(3 * _ncol, 3 * _nrow), squeeze=False)
    # Plot 2: thermistor/airflow ratio vs airflow rate, with a binned median (1 Hz bins)
    _f2, _ax2 = plt.subplots(_nrow, _ncol, figsize=(3 * _ncol, 3 * _nrow), squeeze=False)
    for _k, (_name, _c) in enumerate(win.items()):
        _a1, _a2 = _ax1.flat[_k], _ax2.flat[_k]
        _th, _af = _c["thermistor"], _c["airflow"]
        _m = max(_th.max(), _af.max(), 1)
        _a1.scatter(_af, _th, s=5, alpha=0.25)
        _a1.plot([0, _m], [0, _m], "k--", lw=1)
        _a1.set_title(_name.replace("2026-", ""), fontsize=7)
        _a1.set_xlabel(f"airflow breaths / {WIN_S} s", fontsize=7)
        _a1.set_ylabel("thermistor", fontsize=7)

        _ok = _af > 0
        _rate, _ratio = _af[_ok] / WIN_S, _th[_ok] / _af[_ok]
        _a2.scatter(_rate, _ratio, s=5, alpha=0.25)
        _bins = np.arange(0, _rate.max() + 1, 1.0) if len(_rate) else []
        for _lo in _bins:
            _sel = (_rate >= _lo) & (_rate < _lo + 1)
            if _sel.sum() >= 5:
                _a2.plot(_lo + 0.5, np.median(_ratio[_sel]), "o", color="C3", ms=4)
        _a2.axhline(1, color="k", ls="--", lw=1)
        _a2.set_title(_name.replace("2026-", ""), fontsize=7)
        _a2.set_xlabel("airflow rate in window (Hz)", fontsize=7)
        _a2.set_ylabel("n_th / n_af", fontsize=7)
        _a2.set_ylim(0, 2)
    for _ax in list(_ax1.flat[_n:]) + list(_ax2.flat[_n:]):
        _ax.axis("off")  # unused panels
    _f1.tight_layout()
    _f2.tight_layout()

    mo.vstack([
        mo.md("**Plot 1.** Thermistor vs airflow breath count per 5 s window. Dashed line: y = x."),
        _f1,
        mo.md("**Plot 2.** Thermistor/airflow ratio vs airflow rate. Red dots: median ratio in 1 Hz "
              "bins (only bins with at least 5 windows). Dashed line: ratio = 1."),
        _f2,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Sensitivity check

    **What:** recompute the overall breaths/s for every combination of
    $\text{PROM\_K}\in\{0.3, 0.5, 0.8\}$ and $\text{MIN\_GAP\_S}\in\{0.05, 0.07, 0.1\}$ (9 pairs).

    **Why:** the detector has two free numbers. If the A/B/C verdict flips when we nudge them, it is
    a property of our choices, not of the sensors. **A conclusion only counts if it survives these
    changes**: the *ranking* of the sensors (and which of A/B/C fits) should stay the same even if
    all the absolute rates move up or down together.

    The first table gives, for each sensor, the **median over recordings** of breaths/s for each
    pair. The last row counts the recordings where the thermistor's rate is below the airflow rate
    (the signature of A). The full per-recording table is saved to
    `results/breathing_rate/sensitivity.csv`.
    """)
    return


@app.cell
def _(OUT, SENSORS, SENS_G, SENS_K, combos, mo, pd, store):
    _rows = []
    for _name, _rec in store.items():
        for _s in SENSORS:
            for _k, _g in combos:
                _rows.append({
                    "recording": _name, "sensor": _s, "prom_k": _k, "min_gap_s": _g,
                    "breaths_per_s": len(_rec["peaks"][(_s, _k, _g)]) / _rec["duration"],
                })
    sens = pd.DataFrame(_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    sens.round(3).to_csv(OUT / "sensitivity.csv", index=False)

    # Only the 3 x 3 grid in the summary (the main pair is part of it when it is on the grid)
    _grid = sens[sens["prom_k"].isin(SENS_K) & sens["min_gap_s"].isin(SENS_G)].copy()
    _grid["pair"] = "K=" + _grid["prom_k"].astype(str) + ", gap=" + _grid["min_gap_s"].astype(str)
    _med = _grid.pivot_table(index="sensor", columns="pair", values="breaths_per_s", aggfunc="median")
    _med = _med.loc[SENSORS].round(2)

    _wide = _grid.pivot_table(index=["recording", "pair"], columns="sensor", values="breaths_per_s")
    _n_lower = (_wide["thermistor"] < _wide["airflow"]).groupby("pair").sum()
    _med.loc["n recordings with th < af"] = _n_lower.reindex(_med.columns).astype(int).astype(object)
    _med.loc["of"] = len(store)
    mo.vstack([
        mo.md(f"Saved `{OUT / 'sensitivity.csv'}`."),
        mo.ui.table(_med.reset_index().rename(columns={"index": "row"}), selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Interpretation (to fill in)

    ### What I found

    -

    ### Which explanation (A/B/C) fits, per mouse

    | Mouse | Fits | Evidence |
    |---|---|---|
    | M1 | | |
    | M2 | | |
    | M3 | | |
    | M4 | | |
    | M5 | | |
    | M6 | | |

    ### Decision: reference sensor

    -

    ### Limitations

    - **No sensor is ground truth.** We can only compare sensors with each other. If two of them
      agree, that is evidence, not proof. **Video (nose motion) is the independent tiebreaker** to
      use later.
    -
    """)
    return


if __name__ == "__main__":
    app.run()
