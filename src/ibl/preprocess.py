"""Preprocessing building blocks for the masked-sensor model (step 1).

Pipeline idea, in plain words: each sensor is recorded at 1000 Hz, but breathing
is slow (under ~15 Hz). So we (1) filter away everything outside the breathing
band, (2) keep every 10th sample (100 Hz) to make the data 10x smaller,
(3) rescale so the three sensors are comparable, and (4) get the breathing
*phase* (where in the breath cycle we are) as the thing the model must predict.
"""
import numpy as np
from scipy import fft, signal
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

FS_RAW = 1000   # sampling rate of the raw recordings (Hz)

# ---- quality thresholds: provisional — check by eye ---------------------------------------
# A moment is "OK" when the local signal size (envelope) is between 0.25x and 4x its
# session-wide typical size. Much smaller = sensor went quiet; much bigger = artifact.
QUAL_LOW = 0.25   # provisional — check by eye
QUAL_HIGH = 4     # provisional — check by eye

# ---- pause thresholds: provisional — check by eye ------------------------------------------
PAUSE_K = 0.35        # provisional — airflow is "quiet" when its envelope < 0.35x its local typical size
PAUSE_MIN_S = 0.3     # provisional — quiet must last at least this long (seconds) to count as a pause
PAUSE_MERGE_S = 0.2   # provisional — two pauses closer than this (seconds) are merged into one
# Candidates shorter than this are NOT pauses and NOT airflow failures: they are shorter than one
# breath (usually the natural flow reversal at the end of a breath), so airflow quality stays OK.
PAUSE_COUNT_MIN_S = 0.5   # provisional — check by eye
# Pause CONFIRMATION counts thermistor breath peaks inside a candidate (detector settings as the
# thermistorTruth notebook, hence 0.5). Fewer than MIN_BREATH_PEAKS peaks -> real pause; that many or
# more AND at a breathing rate -> breathing continued, so the airflow sensor failed ("airflow-flat-only").
CONFIRM_PROM_K = 0.5      # provisional — check by eye
MIN_BREATH_PEAKS = 2      # provisional — check by eye
# ... and those peaks must also come at a BREATHING RATE (peaks per second of candidate). In seed-2 checks,
# long pauses (1-3 s) contained two slow thermistor bumps and were wrongly called flat-only; two peaks
# spread over 2 s is 1 per second, far slower than breathing.
MIN_BREATH_RATE_HZ = 1.5  # provisional — check by eye
LOCAL_WIN_S = 60      # "local typical size" = median envelope over a rolling 60-s window


def bandpass(x, lo, hi, fs=1000, order=3):
    """Keep only frequencies between `lo` and `hi` Hz (Butterworth band-pass).

    Filters forward and then backward ("filtfilt"), so the output is not shifted
    in time. Implemented with second-order sections (`sosfiltfilt`), the numerically
    safer form of the same filter; it matters here because 0.5 Hz is very low
    compared with a 1000 Hz sampling rate.
    """
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def to_100hz(x):
    """Downsample 1000 Hz -> 100 Hz by keeping every 10th sample (x[::10]).

    ONLY call this after a low-pass/band-pass with a top edge <= 15 Hz. Why: keeping
    every 10th sample is only safe if nothing above the new Nyquist limit (50 Hz)
    is left in the signal; otherwise fast activity gets "folded" down into the
    slow band and looks like fake slow signal (aliasing).
    """
    return x[::10]


def robust_normalize(x):
    """Rescale x so typical values are ~0 and typical spread is ~1, ignoring outliers.

    (x - median) / (1.4826 * MAD), then clip to +-10. MAD = median absolute deviation;
    the 1.4826 factor makes it comparable to a standard deviation for bell-shaped data.
    Median/MAD are used instead of mean/std so big artifacts don't distort the scale.
    Returns (normalized, median, scale) so the same transform can be undone/reused.
    """
    med = np.median(x)
    scale = 1.4826 * np.median(np.abs(x - med))
    if scale == 0:                      # flat signal: avoid dividing by zero
        scale = 1.0
    return np.clip((x - med) / scale, -10, 10), med, scale


def hilbert_phase(x):
    """Instantaneous phase (angle in radians, -pi..pi) of a band-passed signal.

    The Hilbert transform turns the signal into a complex number whose angle says
    where we are in the cycle. The FFT is padded to a "fast" length (scipy hilbert
    can be extremely slow on awkward lengths), then cut back to len(x).
    """
    n = len(x)
    analytic = signal.hilbert(x, N=fft.next_fast_len(n))[:n]
    return np.angle(analytic)


def _envelope(x, fs=100):
    """How big the signal is at each moment: |hilbert| (FFT padded to a fast length)."""
    n = len(x)
    return np.abs(signal.hilbert(x, N=fft.next_fast_len(n))[:n])


def rolling_median_envelope(env, fs=100, win_s=LOCAL_WIN_S):
    """A slowly-changing "typical signal size": median of `env` over a rolling `win_s` window.

    For speed this is done in two steps: take the median of every 1-s bin, then a rolling
    median over `win_s` of those bin values, then stretch back to one value per sample.
    (A direct 60-s rolling median over millions of samples would take minutes.)
    """
    b = int(fs)                                      # samples per 1-s bin
    nb = len(env) // b
    if nb < 1:                                       # recording shorter than 1 s: one global value
        return np.full(len(env), np.median(env))
    bins = np.median(env[: nb * b].reshape(nb, b), axis=1)
    local = median_filter(bins, size=max(1, int(win_s)), mode="nearest")
    centers = (np.arange(nb) + 0.5) * b
    return np.interp(np.arange(len(env)), centers, local)


def quality_flag(x_filtered_100hz, fs=100, return_ratio=False):
    """Boolean array: True where the sensor looks usable.

    Steps: envelope = how big the signal is at each moment (|hilbert|), smoothed over
    0.5 s with a moving median (robust to spikes); divide by the LOCAL typical envelope
    (rolling 60-s median, so slow drifts in sensor size are tolerated); OK where
    QUAL_LOW <= ratio <= QUAL_HIGH.

    Limitation: this looks at amplitude ONLY. It catches broken sensors (flat signal,
    huge spikes) but not signals that look normal without containing breathing
    (e.g. M2 LFP, whose size is normal but which does not follow the breathing).
    If return_ratio=True, also returns the ratio (envelope / local median envelope).
    """
    n = len(x_filtered_100hz)
    env = median_filter(_envelope(x_filtered_100hz), size=int(0.5 * fs), mode="nearest")  # 0.5-s moving median
    ref = rolling_median_envelope(env, fs)
    ratio = np.divide(env, ref, out=np.zeros(n), where=ref > 0)   # dead stretch (ref = 0) -> ratio 0 -> not OK
    ok = (ratio >= QUAL_LOW) & (ratio <= QUAL_HIGH)
    return (ok, ratio) if return_ratio else ok


def _runs(mask):
    """Start/end (end exclusive) of every stretch of True in a boolean array."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.where(edges == 1)[0], np.where(edges == -1)[0]


# ---- breath-peak detector: COPIED from scripts/thermistorTruth/breathing_rate_marimo.py ----------
# (that file is a notebook and can't be imported; the original is not modified).
# Same parameters and same filter form as there, so peak counts match results/breathing_rate/.
DETECT_BAND = (0.5, 15)   # Hz, band used before detecting breaths
MIN_GAP_S = 0.07          # two breaths are never closer than this (seconds)
PROM_K = 0.5              # a peak must stand out by >= PROM_K * local signal size
SCALE_WIN_S = 10          # seconds per block for the local signal size


def _local_scale(x, block_s=SCALE_WIN_S):
    """Typical signal size (MAD) in consecutive 10-s blocks, interpolated to one value per sample."""
    B = int(block_s * FS_RAW)
    centers, mads = [], []
    for s in np.arange(0, len(x), B):
        seg = x[s:s + B]
        mads.append(np.median(np.abs(seg - np.median(seg))))
        centers.append(s + len(seg) / 2)
    return np.interp(np.arange(len(x)), centers, mads)


def breath_peaks(x_raw_1000hz, prom_k=PROM_K):
    """Sample indices (at 100 Hz) of detected breaths in a raw 1000-Hz signal.

    Band-pass 0.5-15 Hz, then keep peaks that are >= MIN_GAP_S apart and whose prominence
    is >= `prom_k` (default PROM_K) x the local signal size. Same detector as the thermistorTruth breath-rate
    notebook. Used on the thermistor, which shows a clear bump for every real breath.
    """
    b, a = signal.butter(3, DETECT_BAND, btype="band", fs=FS_RAW)
    xf = signal.filtfilt(b, a, x_raw_1000hz)
    scale = _local_scale(xf)
    peaks, props = signal.find_peaks(xf, distance=int(MIN_GAP_S * FS_RAW), prominence=0, wlen=2 * FS_RAW)
    peaks = peaks[props["prominences"] >= prom_k * scale[peaks]]
    return peaks // 10                                   # 1000 Hz -> 100 Hz sample index


def airflow_dips(x_raw_1000hz):
    """Sample indices (100 Hz) of airflow "dips": breath peaks of the NEGATED airflow signal.

    Same detector as `breath_peaks`, applied to -airflow. Used as a tiebreaker for the
    thermistor: airflow dips are an independent count of breaths.
    """
    return breath_peaks(-np.asarray(x_raw_1000hz))


def target_confidence(phase, peaks_100hz, valid, fs=100, win_s=5):
    """Boolean array (one per sample): False inside 5-s windows where the thermistor's Hilbert
    cycle count and breath-peak count differ by more than 1 (so its phase may not be a clean
    one-cycle-per-breath target there).

    Hilbert cycle = the phase wraps from near +pi to near -pi. Windows are non-overlapping
    5-s blocks, and only windows that are valid all the way through (`valid` True everywhere:
    no pause, thermistor quality OK) are compared; every other sample stays True, because
    those samples are excluded from scoring by the pause / quality masks anyway.
    """
    n, W = len(phase), int(win_s * fs)
    nw = n // W
    wrap = (phase[:-1] > np.pi / 2) & (phase[1:] < -np.pi / 2) & valid[:-1] & valid[1:]
    wrap_idx = np.where(wrap)[0] + 1
    peaks = np.asarray(peaks_100hz)
    h = np.bincount(wrap_idx[wrap_idx < nw * W] // W, minlength=nw)       # Hilbert cycles per window
    p = np.bincount(peaks[peaks < nw * W] // W, minlength=nw)             # breath peaks per window
    full_valid = valid[: nw * W].reshape(nw, W).all(axis=1)
    bad = full_valid & (np.abs(h - p) > 1)
    conf = np.ones(n, dtype=bool)
    conf[: nw * W] = np.repeat(~bad, W)
    return conf


def _ratio(x_100hz, fs=100):
    """Envelope of a 100-Hz signal divided by its rolling 60-s median envelope."""
    env = _envelope(x_100hz)
    ref = rolling_median_envelope(env, fs)
    return np.divide(env, ref, out=np.zeros(len(env)), where=ref > 0)


def pause_label(airflow_1_15_100hz, thermistor_peaks_100hz, lfp_1_15_100hz=None, fs=100):
    """Find breathing pauses. Returns (pause, airflow_flat_only, starts, ends, lfp_drop).

    Why airflow decides: when breathing stops, only the airflow sensor goes flat. The
    thermistor drifts slowly (the nose temperature relaxing) and the LFP keeps small activity,
    so asking "ALL sensors quiet" under-labels pauses and depends on each mouse's LFP.

    Rule:
      1. Candidate: airflow envelope ratio (vs rolling 60-s median) < PAUSE_K for at least
         PAUSE_MIN_S; candidates closer than PAUSE_MERGE_S are merged.
      2. Candidates shorter than PAUSE_COUNT_MIN_S (0.5 s) are NOT a pause and NOT airflow-flat-only,
         and airflow quality stays OK: shorter than one breath, usually the natural flow reversal at
         the end of a breath.
      3. Longer candidates: count thermistor breath peaks inside. Airflow-flat-only only if there are
         at least MIN_BREATH_PEAKS (2) peaks AND they occur at a breathing rate
         (peaks / duration >= MIN_BREATH_RATE_HZ, 1.5 per second); the caller then marks airflow
         quality NOT OK there (breathing continued, so the airflow sensor probably failed).
         Otherwise confirmed pause. Why: a single slow thermistor hump during a pause shows up as
         one big peak, so "any peak" wrongly rejected real pauses; and in seed-2 checks, long pauses
         (1-3 s) had two slow bumps, which is far too slow to be breathing.
      4. Extra, not required: for each confirmed pause, did the LFP ratio also drop below
         PAUSE_K (median over the pause)? Returned as `lfp_drop`, one bool per confirmed pause
         (all False if no LFP given).

    Returns boolean arrays `pause` and `airflow_flat_only` (one value per sample), the sample
    `starts`/`ends` of the confirmed pauses (end exclusive) and `lfp_drop` (bool per pause).
    """
    n = len(airflow_1_15_100hz)
    quiet = _ratio(airflow_1_15_100hz) < PAUSE_K
    starts, ends = _runs(quiet)
    keep = (ends - starts) >= PAUSE_MIN_S * fs           # drop very short quiet stretches
    starts, ends = starts[keep], ends[keep]
    merged = []                                          # merge candidates separated by a tiny gap
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < PAUSE_MERGE_S * fs:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    lfp_ratio = _ratio(lfp_1_15_100hz) if lfp_1_15_100hz is not None else None
    peaks = np.sort(np.asarray(thermistor_peaks_100hz))
    pause = np.zeros(n, dtype=bool)
    flat_only = np.zeros(n, dtype=bool)
    p_start, p_end, lfp_drop = [], [], []
    for s, e in merged:
        if e - s < PAUSE_COUNT_MIN_S * fs:                # shorter than one breath: ignore completely
            continue
        n_breaths = np.searchsorted(peaks, e) - np.searchsorted(peaks, s)   # thermistor peaks in [s, e)
        breathing = n_breaths >= MIN_BREATH_PEAKS and n_breaths / ((e - s) / fs) >= MIN_BREATH_RATE_HZ
        if not breathing:                                 # no breaths at a breathing rate (slow humps only): a real pause
            pause[s:e] = True
            p_start.append(s); p_end.append(e)
            lfp_drop.append(bool(lfp_ratio is not None and np.median(lfp_ratio[s:e]) < PAUSE_K))
        else:                                             # breaths at a breathing rate inside: airflow failed
            flat_only[s:e] = True
    return pause, flat_only, np.array(p_start, dtype=int), np.array(p_end, dtype=int), np.array(lfp_drop, dtype=bool)


def emg_envelope(emg_ch0_1000hz):
    """Muscle-activity level over time, at 100 Hz.

    Band-pass 30-300 Hz (muscle activity lives there), rectify (take the absolute
    value so bursts become positive bumps), average over 0.25 s (a smooth "how active
    is the muscle" curve), then keep every 10th sample -> 100 Hz.
    """
    y = np.abs(bandpass(emg_ch0_1000hz, 30, 300, fs=1000))
    y = uniform_filter1d(y, size=250, mode="nearest")               # 0.25 s at 1000 Hz
    return y[::10]


def target_confidence_centred(phase, peaks_100hz, valid, fs=100, step_s=1, win_s=3):
    """Finer-grained trust map for the thermistor phase target: one decision per 1-s step.

    For each 1-s step, compare the thermistor's Hilbert cycle count (phase wraps) with its breath-peak
    count in a 3-s window CENTRED on that step (the step plus 1 s on each side). The step is NOT
    confident (False) if the two counts differ by more than 1. Windows that touch a pause / bad
    quality (`valid` False anywhere) or run past the recording's ends are not compared: those steps
    stay True, because the pause / quality masks already exclude them from scoring.
    """
    n, B = len(phase), int(step_s * fs)
    nb = n // B
    wrap = (phase[:-1] > np.pi / 2) & (phase[1:] < -np.pi / 2) & valid[:-1] & valid[1:]
    wrap_idx = np.where(wrap)[0] + 1
    peaks = np.asarray(peaks_100hz)
    h = np.bincount(wrap_idx[wrap_idx < nb * B] // B, minlength=nb)       # cycles per 1-s step
    p = np.bincount(peaks[peaks < nb * B] // B, minlength=nb)             # peaks per 1-s step
    v = valid[: nb * B].reshape(nb, B).all(axis=1)                        # step fully valid?
    k = win_s // step_s                                                   # steps per window (3)
    half = k // 2
    conf_step = np.ones(nb, dtype=bool)
    for b in range(half, nb - half):                                      # steps with a full centred window
        sl = slice(b - half, b - half + k)
        if v[sl].all() and abs(h[sl].sum() - p[sl].sum()) > 1:
            conf_step[b] = False
    conf = np.ones(n, dtype=bool)
    conf[: nb * B] = np.repeat(conf_step, B)
    return conf


# Per-sample noise types, in priority order (a sample gets the first one that applies).
# There is deliberately no "movement" type: EMG column 0 showed no activity at the largest airflow
# spikes (results/masked_model/emg_check_M3.png), so EMG does not capture these artifacts. emg_rel is
# still stored in the files.
NOISE_CALM, NOISE_NEAR_PAUSE, NOISE_ARTIFACT = 0, 1, 2
NOISE_NAMES = {0: "calm", 1: "near_pause", 2: "artifact"}


def _dilate(mask, half_samples):
    """Grow every True stretch by `half_samples` on each side (i.e. 'within +-X seconds')."""
    return maximum_filter1d(mask.astype(np.uint8), size=2 * half_samples + 1) > 0


def sample_noise_types(quality, missing, pause, fs=100):
    """One noise type per sample and per TARGET sensor -> int8 array (N, 3).

    Priority order (first that applies wins):
      artifact   : any NON-target available sensor has bad quality, widened by +-0.5 s
                   (so it differs for each target: it is about the sensors we would predict FROM)
      near_pause : within 1 s of a confirmed pause
      calm       : none of the above
    """
    n = len(pause)
    near_pause = _dilate(pause, int(1.0 * fs))
    out = np.zeros((n, 3), dtype=np.int8)
    for t in range(3):
        bad = np.zeros(n, dtype=bool)
        for s in range(3):
            if s != t and not missing[s]:                                  # missing sensors never count as "bad"
                bad |= ~quality[:, s]
        artifact = _dilate(bad, int(0.5 * fs))
        out[:, t] = np.where(artifact, NOISE_ARTIFACT, np.where(near_pause, NOISE_NEAR_PAUSE, NOISE_CALM))
    return out
