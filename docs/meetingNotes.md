# PI meeting prep — 2026-12-01

## Opening
"I checked whether the three sensors hold up across all six mice. They mostly
do, but I found a few sensor issues I can't resolve without knowing the setup —
that's mainly what I'd like to ask you about."

---

## Context: the dataset
- 33 sessions; 31 have airflow + thermistor + LFP (~49 h, 6 mice).
  Per mouse: M1 8.1, M2 7.8, M3 9.0, M4 14.6, M5 8.6, M6 1.0 h.
- 2 early M2 sessions: no airflow (only sessions with chest).
- LFP re-referenced to an EMG electrode in 12 sessions
  (all M2 → CH20; M3 until 07-10 and M4 07-15 → CH19).
- Analysed 10 sessions (all 6 mice, both LFP types), 21.6 h.

**Questions**
- Why are many sessions so short (a few minutes)?
- Several long sessions list no videos — do they exist?

---

## Plot 1 — Agreement across mice
**Method:** band-pass 1–15 Hz → Hilbert phase → PLV in 5-s windows. Chance:
airflow shifted by 20 random offsets (≥30 s); chance95 = PLV random pairs beat
only 5% of the time. Plotted: fraction of real windows above chance95
(~5% expected by luck).

**Shows**
- Thermistor–airflow: 76–97% of windows above chance, every mouse.
- LFP above chance in 9/10 sessions; strong in M4/M6 (~87–91%), weak in M5
  (28%), at chance in M2 (3%, 0%).
- Airflow–LFP weakest pair in all 10.
- Ranking from _000 held in 7/10; in M4 and M6 the LFP beats airflow.
- Control: EKG–airflow PLV ~0.06 → no sign airflow tracks the heartbeat.

**Means**
- Sensors share a breathing rhythm in every mouse → fusion makes sense.
- No sensor is reliable everywhere; best sensor differs by mouse → model must
  learn how much to trust each sensor, test on held-out mice.

**Questions**
- M2's LFP carries no breathing signal. It was re-referenced to CH20 (a muscle
  electrode, before filtering); M4 used CH19 and is fine. Was CH20 noisy in M2?
- Why were sessions re-referenced? Can I get the raw Open Ephys recordings?
  (The dataset has only timestamps, and CH20 is saved filtered 10–400 Hz, so
  I can't undo it for the breathing band.)
- Where does the electrode strip sit? I'm using the most anterior channel (CH9).

**Caveats**
- Raw PLV is higher in M1 partly because M1 breathes more regularly (higher
  chance level) — the fraction measure corrects for this.
- chance95 comes from thermistor–airflow shifts, reused for LFP pairs.
- Mostly one session per mouse; descriptive, not statistical tests.

---

## Plot 2 — Breath detector check (screenshot, _000 clean 295–300 s / messy 90–95 s)
**Method:** peaks found by code over the whole recording (≥70 ms apart,
prominence ≥ 0.5 × local signal size); checked by eye on these windows.

**Shows**
- Thermistor (10) and LFP (11): one dot per breath in the clean window.
- Airflow (22): each breath = one sharp dip + two small upward bumps →
  detector counts two per breath.
- Messy window: airflow has huge movement spikes and counts noise; all three
  sensors go quiet together at ~92–93 s.

**Means**
- Airflow isn't wrong, it's lopsided: its one-per-breath marker is the dip.
- Airflow is least reliable during movement.
- "All sensors quiet together" looks like a real pause, not sensor failure.

**Questions**
- What type of airflow sensor is it? Does it detect direction, and which way
  is inhale?
- Where is the thermistor — inside the nose or in front of it?
- Could the ~92–93 s pause be swallowing? Do you have lick / reward / wheel
  times to line up against it?

**Caveats**
- Airflow not yet re-counted on the dips (expect ratio to thermistor ≈ 1).

---

## Plot 3 — Breaths per second (`results/figures/breaths_per_s.png`)
**Shows**
- Thermistor 2.0–3.1/s, stable across detector settings.
- Airflow 4.0–6.1/s, ≈2× thermistor in every recording (ratio 0.43–0.55).
- LFP 3.4–5.6/s, in between; M2 LFP 7.9/s = noise.

**Means**
- Thermistor gives a normal resting rate → best reference for now.
  (Its 1.2 Hz spectrum peak was misleading.)
- Airflow's high rate, "extra cycles" and ¼-cycle lead may partly come from
  its lopsided waveform → Hilbert phase on 1–15 Hz is a poor target;
  move to breath-based phase (onsets).
- M2 LFP confirmed as no breathing signal by a second method.

**Questions**
- What resting rate do you see in head-fixed mice — does 2–3/s sound right?
- Which sensor does the lab usually treat as the breathing reference?

**Caveats**
- LFP can have extra peaks (own rhythms), so its count is less clean.
- No sensor is ground truth; video (nose motion) is the tiebreaker later.

---

## Big-picture questions (leave time — these set the next month)
1. End goal: one fused breathing signal, or three cleaned sensors?
   How do we judge success?
2. Sleep: do any sessions have sleep scoring? Long sessions likely include sleep.
3. Filter band: keep 1–15 Hz? (Wide = messy phase; narrow loses sniffing.)
4. Videos for the long sessions?
5. My plan — does this order make sense?
   fix airflow count → pause detector → breath-based target → simple
   baselines → only then a network.

## Next steps (after the meeting)
- Re-count airflow on dips; confirm ratio ≈ 1.
- M2: check if all 10 LFP channels look identical / track CH20 or EKG.
- Narrow-band agreement (0.8–5 Hz) on all 10 sessions.
- Validate breathingPause.py on _000 (must find ~88 s, ~92.5 s).
- Update notes with corrections (polarity, EKG wording, A/B/C logic).