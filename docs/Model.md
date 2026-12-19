## 2026-11-20 - Data inventory (all 33 sessions)

### Why
Before building the model, I needed to know exactly how much data actually contains the three core sensors (thermistor, LFP, airflow). Here is the blueprint: hide one sensor, predict it from the others, -> only sessions with all three sensors count.

### What I did
1. scripts/thermistorTruth/inventory.py compared metadata (`respiration_available`) with the actual signals (sensor flat = all zeros).
2. Fetched all 33 session_info.json and read all 33 metadata files
3. Signal checked for the 4 M1 sessions, the other 29 rely on metadata only

### What I learned
- Missing sensors are saved as files full of zeros so a file existing  does not mean the sensor was recorded. Use metadata, verify against signal. 
- Metadata: claim about the data; signal: evidence 

### Results
- 31 of 33 recordings have all three sensors, 49 hours in total
- Time is unevenly distributred amongst different mice: M1 8.1, M2 7.8, M3 9.0, M4 14.6, M5 8.6, M6 1.0 hours
- 2 early M2 recordings have no airflow sensor(have chest sensor)
- LFP exists in every session
    - Note: in 12 recordings, emg signal was subtracted from brain signal, but this was not done in the other recordings
    - This change happens within M3 and M4: M3 is re-referenced until 07-10 but not on 07-22, and M4 is re-referenced on 07-15 but not from 07-16 on.
- My earlier analysis came from one 6-min recording, so those results need re-checking.

**Questions:**
- Why was a muscle electrode subtracted from the brain signal in some
  recordings, do I need the unprocessed version?
- Why are many recordings so short (a few minutes)?
- Which recordings have sleep stages marked?
- Where are the videos for the long recordings that list none?


### Selecting recordings
Guidelines I followed to ensure diverse sampling: 
- Every mouse included 
- Longer recordings if available
- Include re-referenced and not for LFP from same mouse if possible 
- Keep around 4GB
- Tie breaker: recordings with videos 

### Proposed selection ###

| Mouse | Recording | Hours | LFP | Videos | Why this one |
|---|---|---|---|---|---|
| M2 | 2026-06-26_13-50-42_000 | 3.54 | re-referenced | 4 | longest M2 |
| M3 | 2026-07-22_15-13-00_000 | 2.60 | normal | 2 | only normal-LFP M3 |
| M4 | 2026-07-15_13-12-49_000 | 2.90 | re-referenced | 0 | pair: re-ref… |
| M4 | 2026-07-16_12-13-12_002 | 1.37 | normal | 4 | …vs normal, one day apart |
| M5 | 2026-07-23_10-39-38_001 | 2.08 | normal | 2 | longest M5 |
| M6 | 2026-08-05_16-44-36_000 | 0.97 | normal | 2 | only M6 recording |

Total: 13.5 h (roughly 3.8 GB, alf + metadata only). With M1, we have 21.6 hours total, all 6 mice and both LFP types. 

Downloaded alf for all 6 recordings; 10 sessions checked against metadata, all OK

### Do sensor-agreement findings from first session hold across sessions? ###
 agreement.py checks whether or findings from _000 holds across recordings and other mice. 

Data: 10 recordings, 6 mice (M1 ×4, M2, M3, M4 ×2, M5, M6), 21.6 h.

## Pipeline ## (same method as _000)
1. Load thermistor, airflow, LFP channel 0, and EKG. All at 1000Hz on same clock 
2. Band pass 1-15 Hz (butterworth filter order 3, filtfilt = no time shift) 
    - filtfilt filters forwards then backwards so delays cancel. This only works because we have offline complete data
    - Keeps the breathing range (rest ~2-4 Hz, sniffing up to ~12 Hz)
3. Hilbert transform -> phase = location in breathing cycle 
    - phase puts all the sensors on the same units so we can compare them
4. Phase Locking Value (PLV) for each sensor pair over 5-s windows, sliding by 1s. 
    - PLV: how constant the timing between two sensors is (1: perfectly locked, 0: no consistent timing)
5. Median PLV per recording = the typical moment (not dragged down by brief failures)
6. Chance level: shift airflow by 20 random amounts (>= 30s), compare with thermistor. 
    - shifting destroys real timing but keeps everything else.
    - chance95: top 5% of "luck values" from the shifted signals 
7. Fraction of real windows above chance95
    - chance alone gives it ~5%, so more would be real agreement 
8. Control: EKG vs airflow PLV
    - checks that heartbeat (8-12 Hz) isn't being picked up by airflow 


### Results over chosen sessions ###

subject                 session  hours  lfp_reref  th_af  th_lfp  af_lfp
     M1 2026-06-18_16-25-09_000   0.11      False   0.72    0.62    0.38

- This is our sanity check on the same session the pipeline was ran on
    - M1 ... _000: the 6-minute recording you analysed by hand in October
    - hours 0.11: 0.11 h ≈ 6.6 minutes
    - lfp_reref False: the LFP was not re-referenced in this recording
    - th_af 0.72: median PLV between thermistor and airflow
    - th_lfp 0.62: median PLV between thermistor and LFP
    - af_lfp 0.38: median PLV between airflow and LFP
    - numbers match pipeline results, so differences across sessions reflect data and not code 


### Predictions (written before running agreement.py)
1. In every session, all three pairs are above chance.
2. Ranking holds: thermistor–airflow > thermistor–LFP > airflow–LFP.
3. LFP pairs are lower in re-referenced sessions (M2, M4 07-15).
4. EKG–airflow PLV is near chance (airflow isn't dominated by heartbeat).

Prediction 1 unchanged ("above chance"); the test changed. Old test (median vs chance95) asked whether a typical real window beats a lucky random one, which is too strict. New test: fraction of real windows above chance95, vs ~5% by luck. Changed after seeing results.


## Therm-airflow PLV Result
subject  session                  th_af  chance95  frac_th_af
     M1  2026-06-18_16-25-09_000   0.72      0.37        0.94
     M1  2026-06-18_16-25-09_001   0.77      0.43        0.96
     M1  2026-07-09_14-23-53_002   0.64      0.38        0.97
     M1  2026-07-21_11-48-31_000   0.66      0.38        0.97
     M2  2026-06-26_13-50-42_000   0.62      0.34        0.97
     M3  2026-07-22_15-13-00_000   0.56      0.40        0.81
     M4  2026-07-15_13-12-49_000   0.50      0.29        0.90
     M4  2026-07-16_12-13-12_002   0.49      0.29        0.85
     M5  2026-07-23_10-39-38_001   0.46      0.30        0.76
     M6  2026-08-05_16-44-36_000   0.52      0.28        0.93

- Thermistor - Airflow
    - th_af: the typical (median) PLV between thermistor and airflow
    - chance95: the PLV that random, shifted signals beat only 5% of the time
    - frac_th_af: the fraction of real 5-second windows above chance95
- Consider M5, this means 76% of windows have therm-airflow agreement higher than  random signals 95% of the time. 
- In every session we see that high percentage of windows show agreement between thermistor and airflow so the sensor tracks the same rhythm in all six mice. M3 and M5 have the most windows without agreement, PLV does not tell us which sensor is to blame or whether the breathing itself is irregular; that needs amplitude, EMG and the third sensor.

## Sensor ranking result
- prediction: thermistor-airflow > thermistor-LFP > LFP-airflow

subject  session                  th_af  th_lfp  af_lfp
     M1  2026-06-18_16-25-09_000   0.72    0.62    0.38   ✓
     M1  2026-06-18_16-25-09_001   0.77    0.53    0.40   ✓
     M1  2026-07-09_14-23-53_002   0.64    0.45    0.30   ✓
     M1  2026-07-21_11-48-31_000   0.66    0.39    0.26   ✓
     M2  2026-06-26_13-50-42_000   0.62    0.17    0.12   ✓
     M3  2026-07-22_15-13-00_000   0.56    0.35    0.29   ✓
     M4  2026-07-15_13-12-49_000   0.50    0.50    0.24   ✗  (tie)
     M4  2026-07-16_12-13-12_002   0.49    0.63    0.24   ✗
     M5  2026-07-23_10-39-38_001   0.46    0.21    0.17   ✓
     M6  2026-08-05_16-44-36_000   0.52    0.58    0.22   ✗

Prediction 2 (ranking holds): 7/10 sessions
- The full ranking from _000 held in 7 of 10 sessions. In M4 and M6, the LFP agreed with the thermistor as well as or better than airflow, so there’s no fixed second-best sensor. Airflow–LFP is the weakest pair in all 10 sessions.
- Likely explanation (hypothesis): airflow carries a lot of fast activity (6–15 Hz), their phases line up least.
    - Evidence: on _000, narrowing the band to 0.8–5 Hz raised airflow–LFP the
    most (0.38 → 0.51). To test: repeat in a narrower band on all sessions.

## Re-referenced LFP

subject  session                  lfp_reref  th_lfp  af_lfp
     M4  2026-07-15_13-12-49_000       True    0.50    0.24
     M4  2026-07-16_12-13-12_002      False    0.63    0.24

- thermistor-lfp is 0.13 higher without re-referencing, airflow-lfp unchanged, in the same mouse 

     M5  2026-07-23_10-39-38_001      False    0.21    0.17
-  counter example where LFP agreement is low without any re-referencing 
- Group medians: thermistor–LFP 0.49 (normal) vs 0.34 (re-referenced), but the
  re-referenced group is only 2 sessions and mixed up with mouse (M2).
- Suggestive, not conclusive: same direction in the group comparison and the
  same-mouse pair (M4); M5 shows LFP agreement can be low for other reasons.
- Practical: treat re-referenced sessions with caution 

## Heartbeat rhythm 
subject  session                  chance95  ekg_af
     M1  2026-06-18_16-25-09_000      0.37    0.06
     M1  2026-06-18_16-25-09_001      0.43    0.05
     M1  2026-07-09_14-23-53_002      0.38    0.09
     M1  2026-07-21_11-48-31_000      0.38    0.06
     M2  2026-06-26_13-50-42_000      0.34    0.06
     M3  2026-07-22_15-13-00_000      0.40    0.06
     M4  2026-07-15_13-12-49_000      0.29    0.08
     M4  2026-07-16_12-13-12_002      0.29    0.07
     M5  2026-07-23_10-39-38_001      0.30    0.06
     M6  2026-08-05_16-44-36_000      0.28    0.07

Prediction 4 (EKG-airflow near chance): 10/10 sessions at or below chance

- PLV between EKG and airflow show no evidence of heartbeat rhythm being picked up in airflow signals 

## Chance levels across mice 

subject  session                  th_af  chance95  frac_th_af
     M1  2026-06-18_16-25-09_000   0.72      0.37        0.94
     M1  2026-06-18_16-25-09_001   0.77      0.43        0.96
     M1  2026-07-09_14-23-53_002   0.64      0.38        0.97
     M1  2026-07-21_11-48-31_000   0.66      0.38        0.97
     M2  2026-06-26_13-50-42_000   0.62      0.34        0.97
     M3  2026-07-22_15-13-00_000   0.56      0.40        0.81
     M4  2026-07-15_13-12-49_000   0.50      0.29        0.90
     M4  2026-07-16_12-13-12_002   0.49      0.29        0.85
     M5  2026-07-23_10-39-38_001   0.46      0.30        0.76
     M6  2026-08-05_16-44-36_000   0.52      0.28        0.93

- Chance levels differ between mice, higher where breathing is more regular like in M1. Relative to each session’s own chance, M4 and M6 agree nearly as well as M1; only M3 and M5 stay clearly lower.


## Main takeaway
- Fusion is worth doing, the sensors track a shared breathing rhythm, but no sensor is reliable everywhere. Agreement varies by mouse and drops in some windows. So the model has to learn how much to trust each sensor and handle stretches where one fails, with extra care for the LFP, which varies most between mice. I'd test it on held-out mice and report results per mouse.


