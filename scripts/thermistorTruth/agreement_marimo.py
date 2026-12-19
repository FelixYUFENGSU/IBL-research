import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import fft, signal

    FS = 1000  # sampling rate (Hz) of every local signal
    ROOT = Path(__file__).resolve().parents[2]
    DATA = ROOT / "data"
    RESULTS = ROOT / "results" / "agreement_sessions.csv"
    return DATA, FS, RESULTS, fft, json, mo, np, pd, plt, signal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sensor agreement across sessions (step 5)

    **Question.** Do the sensor-agreement findings from session `_000` hold across sessions?
    Four signals are recorded at once: **thermistor** (th), **airflow** (af), **LFP** (olfactory
    bulb, channel 0 = most anterior) and **EKG**. If th, af and LFP all track the breathing
    rhythm, their *phases* should stay locked together.

    **Pipeline** (this notebook mirrors `scripts/thermistorTruth/agreement.py`; read-only on `data/`):

    1. band-pass each signal to 1-15 Hz
    2. Hilbert transform → instantaneous phase
    3. phase-locking value (PLV) over 5 s windows, 1 s step, for each sensor pair
    4. compare against a circular-shift chance level
    5. test four predictions per session
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The math

    ### Band-pass and phase

    Each raw signal $x[n]$ (sampled at $f_s = 1000$ Hz) is filtered with a 3rd-order Butterworth
    band-pass, $[f_{lo}, f_{hi}] = [1, 15]$ Hz, applied forward **and** backward (`filtfilt`) so the
    filter adds *zero phase shift*. A phase-shifting filter would bias every pair differently and
    corrupt the comparison.

    The analytic signal is

    $$
    a[n] = \tilde x[n] + i\,\mathcal H\{\tilde x\}[n] = A[n]\,e^{i\varphi[n]},
    \qquad \varphi[n] = \arg a[n]
    $$

    where $\tilde x$ is the filtered signal and $\mathcal H$ the Hilbert transform. $\varphi$ is the
    instantaneous phase; $A$ the amplitude, which we deliberately discard: PLV compares timing only.

    ### Phase-locking value

    For two sensors $p, q$ and a window $w$ of $W = 5\,f_s$ samples:

    $$
    \mathrm{PLV}_{pq}(w) \;=\; \left|\; \frac1W \sum_{n\in w} e^{\,i\,(\varphi_p[n]-\varphi_q[n])} \;\right| \;\in [0,1]
    $$

    * $1$: the phase difference is constant (perfect locking, any fixed lag).
    * $\approx 0$: the phase difference is uniformly spread (no relationship).
    * For $W$ independent random phases, $\mathbb E[\mathrm{PLV}] \approx \sqrt{\pi/W}$, but neighbouring
      samples are strongly correlated, so the *effective* $W$ is far smaller. That is why chance is
      estimated empirically below instead of from this formula.

    ### Sliding window in $O(N)$

    With $z[n]=e^{i(\varphi_p[n]-\varphi_q[n])}$ and cumulative sum $C[k]=\sum_{n<k} z[n]$ (with $C[0]=0$),
    the window sum is a difference of two lookups:

    $$
    \mathrm{PLV}(s) = \frac{\left|\,C[s+W]-C[s]\,\right|}{W},
    \qquad s \in \{0, S, 2S, \dots\},\ S = 1\,\text{s}
    $$

    ### Chance level (circular-shift surrogate)

    Roll airflow by a random shift $\tau_j \ge 30$ s, $j=1..20$, and compute
    $\mathrm{PLV}_{th,\,af_{\tau_j}}$. Shifting keeps airflow's own rhythm and spectrum but destroys
    its timing relative to the thermistor. Pooling all windows from all shifts,

    $$
    \mathrm{chance}_{95} = P_{95}\Big(\{\mathrm{PLV}_{th,\,af_{\tau_j}}(w)\}_{j,w}\Big)
    $$

    A real PLV above $\mathrm{chance}_{95}$ is unlikely (about 5 %) to arise from two unrelated
    rhythms of the same kind.

    > **Limitation.** $\mathrm{chance}_{95}$ comes from shifted airflow vs thermistor and is reused
    > for the LFP pairs; each pair strictly has its own chance level.

    ### Fair test: fraction of windows above chance

    Medians are hard to judge against a threshold, so for each pair we also count the fraction of
    windows exceeding $\mathrm{chance}_{95}$:

    $$
    \mathrm{frac}_{pq} = \frac{1}{|\mathcal W|}\sum_{w\in\mathcal W} \mathbf 1\!\left[\mathrm{PLV}_{pq}(w) > \mathrm{chance}_{95}\right]
    $$

    By construction of a 95th percentile, two *unrelated* signals of the th-af kind would give
    $\mathrm{frac}\approx 0.05$ by luck. A pair is credibly above chance only if its $\mathrm{frac}$ is
    well above $0.05$ (exact only for th-af; the caveat above applies to the LFP pairs).

    ### Predictions tested per session

    | # | Prediction | Condition |
    |---|-----------|-----------|
    | 1 | Every pair is above chance | $\min(\mathrm{th\_af},\mathrm{th\_lfp},\mathrm{af\_lfp}) > \mathrm{chance}_{95}$ |
    | 2 | Ranking holds | $\mathrm{th\_af} > \mathrm{th\_lfp} > \mathrm{af\_lfp}$ |
    | 3 | Re-referenced LFP agrees differently | median PLV of th-LFP and af-LFP, grouped by `lfp_reref` |
    | 4 | Negative control | $\mathrm{ekg\_af} \le \mathrm{chance}_{95}$ (airflow is not just the heartbeat) |

    All pair values reported are the **median over windows**.
    """)
    return


@app.cell
def _(DATA, FS, fft, np, signal):
    def bandpass(x, lo=1, hi=15, order=3):
        # filtfilt = forward + backward pass, so no phase shift is introduced
        b, a = signal.butter(order, [lo, hi], btype="band", fs=FS)
        return signal.filtfilt(b, a, x)


    def get_phase(x):
        n = len(x)
        # Pad the FFT to a "fast" length: hilbert on an awkward length (e.g. a
        # large prime) can be very slow. Then cut back to the original length.
        analytic = signal.hilbert(bandpass(x), N=fft.next_fast_len(n))[:n]
        return np.angle(analytic)


    def sliding_plv(p1, p2, win_s=5, step_s=1):
        # z = unit phasor of the phase difference; the cumulative sum gives
        # every window's sum as C[s+W] - C[s]
        z = np.exp(1j * (p1 - p2))
        cs = np.concatenate([[0], np.cumsum(z)])
        W, S = win_s * FS, step_s * FS
        starts = np.arange(0, len(z) - W, S)
        return np.abs(cs[starts + W] - cs[starts]) / W


    def load(alf, name, channel=None):
        x = np.load(alf / f"_cavelli_{name}.signal.npy", mmap_mode="r")
        if channel is not None:
            x = x[:, channel]
        return np.asarray(x, dtype=np.float64)


    def chance_level(th, af, n_shifts=20, min_shift_s=30, seed=0):
        # P95 of th-vs-shifted-airflow PLV over random circular shifts
        rng = np.random.default_rng(seed)
        shifts = rng.integers(min_shift_s * FS, len(af) - min_shift_s * FS, size=n_shifts)
        null = np.concatenate([sliding_plv(th, np.roll(af, s)) for s in shifts])
        return np.percentile(null, 95), null


    sessions = sorted(f"{a.parent.parent.name}/{a.parent.name}" for a in DATA.glob("M*/*/alf"))
    return bandpass, chance_level, get_phase, load, sessions, sliding_plv


@app.cell(hide_code=True)
def _(mo, sessions):
    picker = mo.ui.dropdown(sessions, value=sessions[0], label="Session")
    mo.md(f"""
    ## 2. Worked example on one session

    Pick a session; the cells below recompute every step for it live (this loads all four signals
    and may take several seconds).

    {picker}
    """)
    return (picker,)


@app.cell
def _(DATA, chance_level, get_phase, json, load, mo, picker, sliding_plv):
    _subject, _session = picker.value.split("/")
    _alf = DATA / _subject / _session / "alf"
    _meta = json.loads((DATA / "all_metadata" / f"{_subject}_{_session}.json").read_text())

    with mo.status.spinner(title=f"Computing {picker.value}"):
        raw_af = load(_alf, "airflow")
        reref = bool(_meta["processing"]["rereferencing"].get("channels_rereferenced"))
        ph = {
            "th": get_phase(load(_alf, "thermistor")),
            "af": get_phase(raw_af),
            "lfp": get_phase(load(_alf, "lfp", channel=0)),  # channel 0 = CH9, most anterior
            "ekg": get_phase(load(_alf, "ekg", channel=0)),
        }
        chance95, null = chance_level(ph["th"], ph["af"])
        plv = {
            "th_af": sliding_plv(ph["th"], ph["af"]),
            "th_lfp": sliding_plv(ph["th"], ph["lfp"]),
            "af_lfp": sliding_plv(ph["af"], ph["lfp"]),
            "ekg_af": sliding_plv(ph["ekg"], ph["af"]),
        }
    return chance95, null, ph, plv, raw_af, reref


@app.cell(hide_code=True)
def _(FS, bandpass, mo, np, ph, plt, raw_af):
    # --- Step view: raw -> band-passed -> phase, for a 10 s excerpt of airflow ---
    _t0 = len(raw_af) // 2          # excerpt from the middle of the recording
    _sl = slice(_t0, _t0 + 10 * FS)
    _t = np.arange(10 * FS) / FS
    _bp = bandpass(raw_af)[_sl]

    _fig, _ax = plt.subplots(3, 1, figsize=(9, 5.5), sharex=True)
    _ax[0].plot(_t, raw_af[_sl], lw=0.8)
    _ax[0].set_ylabel("raw airflow")
    _ax[1].plot(_t, _bp, lw=0.8, color="C1")
    _ax[1].set_ylabel("1-15 Hz")
    _ax[2].plot(_t, ph["af"][_sl], lw=0.8, color="C2")
    _ax[2].set_ylabel(r"phase $\varphi$ (rad)")
    _ax[2].set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    _ax[2].set_xlabel("time in excerpt (s)")
    _fig.tight_layout()

    mo.vstack([
        mo.md(r"""
        **(a) Raw → filtered → phase** for a 10 s airflow excerpt. The phase *wraps* from $\pi$ to
        $-\pi$ once per cycle (a sawtooth); PLV only uses $e^{i\varphi}$, so the wrap is harmless.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(FS, mo, np, ph, plt):
    # --- Phase-difference phasors in one clean and one messy window ---
    _pair = ("th", "af")
    _W = 5 * FS
    _starts = np.arange(0, len(ph["th"]) - _W, FS)
    _z_all = np.exp(1j * (ph["th"] - ph["af"]))
    _cs = np.concatenate([[0], np.cumsum(_z_all)])
    _vals = np.abs(_cs[_starts + _W] - _cs[_starts]) / _W
    _best, _worst = _starts[np.argmax(_vals)], _starts[np.argmin(_vals)]

    _fig, _axes = plt.subplots(1, 2, figsize=(8, 4), subplot_kw={"projection": "polar"})
    for _ax, _s, _label in [(_axes[0], _best, "best window"), (_axes[1], _worst, "worst window")]:
        _z = _z_all[_s:_s + _W][::10]   # thin the points for plotting only
        _ax.scatter(np.angle(_z), np.ones(len(_z)), s=4, alpha=0.3)
        _m = _z_all[_s:_s + _W].mean()
        _ax.annotate("", xy=(np.angle(_m), np.abs(_m)), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color="C3", lw=2))
        _ax.set_title(f"{_label}\nPLV = {np.abs(_m):.2f} (t = {_s / FS:.0f} s)", fontsize=10)
        _ax.set_yticks([])
    _fig.tight_layout()

    mo.vstack([
        mo.md(r"""
        **(b) What PLV measures**, thermistor vs airflow. Each dot is $e^{i(\varphi_{th}-\varphi_{af})}$
        on the unit circle, one per sample in a 5 s window. The red arrow is their **mean**; its length
        is the PLV. Tight cluster → long arrow → locked. Smeared ring → arrow shrinks to 0. The angle
        of the arrow is the typical **lag** between sensors, which PLV ignores.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(chance95, mo, np, null, plt, plv, reref):
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 1]})

    for _k, _c in [("th_af", "C0"), ("th_lfp", "C1"), ("af_lfp", "C2"), ("ekg_af", "C7")]:
        _a.plot(np.arange(len(plv[_k])) / 60, plv[_k], lw=0.6, color=_c, alpha=0.85,
                label=f"{_k} (median {np.median(plv[_k]):.2f})")
    _a.axhline(chance95, color="k", ls="--", lw=1, label=f"chance$_{{95}}$ = {chance95:.2f}")
    _a.set(xlabel="window start (min)", ylabel="PLV", ylim=(0, 1), title="Sliding PLV (5 s windows, 1 s step)")
    _a.legend(fontsize=7, ncol=2, loc="upper right")

    _b.hist(null, bins=50, density=True, color="0.7")
    _b.hist(plv["th_af"], bins=50, density=True, alpha=0.6, color="C0")
    _b.axvline(chance95, color="k", ls="--", lw=1)
    _b.set(xlabel="PLV", title="th-af: real (blue) vs shifted null (grey)")
    _fig.tight_layout()

    _frac = np.mean(plv["th_af"] > chance95)
    mo.vstack([
        mo.md(rf"""
        **(c) Sliding PLV and chance level.** LFP re-referenced: **{reref}**.
        The grey histogram is the circular-shift null; the dashed line is its 95th percentile.
        Fraction of th-af windows above chance: **{_frac:.0%}**.
        `ekg_af` is the negative control and should hug the bottom.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(chance95, mo, np, plv):
    _med = {k: float(np.median(v)) for k, v in plv.items()}
    _pairs = ["th_af", "th_lfp", "af_lfp"]
    _p1 = min(_med[k] for k in _pairs) > chance95
    _p2 = _med["th_af"] > _med["th_lfp"] > _med["af_lfp"]
    _p4 = _med["ekg_af"] <= chance95
    _fr = {k: float(np.mean(plv[k] > chance95)) for k in _pairs}
    mo.md(f"""
    **Predictions for this session**

    | pair | median PLV | fraction of windows > chance₉₅ (≈0.05 by luck) |
    |---|---|---|
    | th_af | {_med['th_af']:.2f} | {_fr['th_af']:.2f} |
    | th_lfp | {_med['th_lfp']:.2f} | {_fr['th_lfp']:.2f} |
    | af_lfp | {_med['af_lfp']:.2f} | {_fr['af_lfp']:.2f} |
    | ekg_af (control) | {_med['ekg_af']:.2f} | n/a |

    chance₉₅ = {chance95:.2f} →
    P1 all above chance: **{_p1}**, P2 ranking th_af > th_lfp > af_lfp: **{_p2}**, P4 ekg_af ≤ chance: **{_p4}**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. All sessions

    The table below is read from `results/agreement_sessions.csv`, produced by
    `python scripts/thermistorTruth/agreement.py` (slow: it processes every recording). The notebook does not
    recompute it, so it stays interactive.
    """)
    return


@app.cell
def _(RESULTS, mo, pd):
    mo.stop(not RESULTS.exists(), mo.md("`results/agreement_sessions.csv` not found: run `scripts/thermistorTruth/agreement.py` first."))
    df = pd.read_csv(RESULTS)
    pairs = ["th_af", "th_lfp", "af_lfp"]
    # Re-derive the prediction flags from the raw columns (same logic as agreement.py)
    df["all_above_chance"] = df[pairs].min(axis=1) > df["chance95"]
    df["ranking_holds"] = (df["th_af"] > df["th_lfp"]) & (df["th_lfp"] > df["af_lfp"])
    mo.ui.table(df, selection=None, page_size=15)
    return df, pairs


@app.cell(hide_code=True)
def _(df, mo, np, pairs, plt):
    _lab = [f"{s}\n{n[:10]}_{n[-3:]}" for s, n in zip(df["subject"], df["session"])]
    _x = np.arange(len(df))
    _fig, _ax = plt.subplots(figsize=(11, 4))
    _w = 0.25
    for _i, (_k, _c) in enumerate(zip(pairs, ["C0", "C1", "C2"])):
        _ax.bar(_x + (_i - 1) * _w, df[_k], _w, label=_k, color=_c)
    _ax.scatter(_x, df["chance95"], marker="_", s=600, color="k", zorder=3, label="chance$_{95}$")
    _ax.scatter(_x, df["ekg_af"], marker="x", color="C3", zorder=3, label="ekg_af (control)")
    _ax.set_xticks(_x, _lab, fontsize=7)
    _ax.set(ylabel="median PLV", ylim=(0, 1))
    _ax.legend(fontsize=8, ncol=5, loc="upper right")
    _fig.tight_layout()

    mo.vstack([
        mo.md(r"""
        **Median PLV per session.** A bar below the black tick is not above the chance level.
        The thick tick is a *single* threshold per session: th-af vs shifted airflow.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(df, mo, np, plt):
    _fc = ["frac_th_af", "frac_th_lfp", "frac_af_lfp"]
    mo.stop(not all(c in df.columns for c in _fc))
    _lab = [f"{s}\n{n[:10]}_{n[-3:]}" for s, n in zip(df["subject"], df["session"])]
    _x = np.arange(len(df))
    _fig, _ax = plt.subplots(figsize=(11, 3.8))
    for _i, (_k, _c) in enumerate(zip(_fc, ["C0", "C1", "C2"])):
        _ax.bar(_x + (_i - 1) * 0.25, df[_k], 0.25, color=_c, label=_k)
    _ax.axhline(0.05, color="k", ls="--", lw=1, label="0.05 expected by luck")
    _ax.set_xticks(_x, _lab, fontsize=7)
    _ax.set(ylabel="fraction of windows > chance$_{95}$", ylim=(0, 1))
    _ax.legend(fontsize=8, ncol=4, loc="upper right")
    _fig.tight_layout()
    mo.vstack([
        mo.md(r"""
        **Fair test per session.** Fraction of 5 s windows whose PLV exceeds $\mathrm{chance}_{95}$.
        A pair that agrees only by luck would sit near the dashed 0.05 line.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(df, mo):
    _n = len(df)
    _p1, _p2 = int(df["all_above_chance"].sum()), int(df["ranking_holds"].sum())
    _p4 = int((df["ekg_af"] <= df["chance95"]).sum())
    _by = df.groupby("lfp_reref")[["th_lfp", "af_lfp"]].median().round(2)
    _fc = ["frac_th_af", "frac_th_lfp", "frac_af_lfp"]
    if all(c in df.columns for c in _fc):
        _fair = mo.vstack([
            mo.md("**Prediction 1 (fair test):** fraction of windows above chance₉₅ "
                  "(≈0.05 expected by luck). Caveat: chance₉₅ is reused for the LFP pairs."),
            mo.ui.table(df[["subject", "session", *_fc]], selection=None, page_size=15),
        ])
    else:
        _fair = mo.callout(mo.md("`frac_th_lfp` / `frac_af_lfp` are not in the CSV yet: "
                                 "re-run `uv run python scripts/thermistorTruth/agreement.py` to add the fair test."),
                           kind="warn")
    mo.vstack([
        mo.md(f"""
        ## 4. Verdict on the four predictions

        | # | Prediction | Sessions satisfying it |
        |---|-----------|------|
        | 1 | all three pairs above chance | **{_p1}/{_n}** |
        | 2 | ranking th_af > th_lfp > af_lfp | **{_p2}/{_n}** |
        | 4 | ekg_af at or below chance | **{_p4}/{_n}** |

        **Prediction 3**: median PLV of the LFP pairs, split by whether the LFP channels were
        re-referenced (`False` = original reference, `True` = re-referenced):
        """),
        mo.ui.table(_by.reset_index(), selection=None),
        _fair,
        mo.md(r"""
        **How to read these.**

        * Prediction 1 (strict) needs the *weakest* pair (usually af-lfp) to beat a threshold that
          was computed from th-af, so it fails whenever LFP agreement is mediocre even though th-af
          itself is clearly above chance.
        * The fair test is more informative: th-af is far above the ~0.05 luck level in every session,
          th-lfp varies widely across sessions, and af-lfp is lower still (see the chart above).
          One re-referenced session (M2) has th-lfp and af-lfp fractions near zero, i.e. no
          detectable LFP agreement at all.
        * Prediction 4 is the sanity check: PLV near or under chance with EKG says airflow is not
          simply the heartbeat leaking in.
        * Only 10 sessions and 6 subjects, so small-count differences (e.g. re-referenced vs not,
          which has just two re-referenced sessions) are descriptive, not tested.
        * Caveat: `chance95` is reused for the LFP pairs, so the LFP fractions are approximate.
        """),
    ])
    return


if __name__ == "__main__":
    app.run()
