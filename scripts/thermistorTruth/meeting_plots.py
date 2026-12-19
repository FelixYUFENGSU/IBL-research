"""Two screen-sharing figures for the PI meeting. Reads only from results/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no GUI window
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
OUT = RESULTS / "figures"

plt.rcParams.update({"axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False})

# Okabe-Ito colour-blind-safe palette; marker shapes differ too.
# Pairs and sensors are different things, so they do not share colours.
PAIRS = [("frac_th_af", "thermistor–airflow", "#0072B2", "o"),
         ("frac_th_lfp", "thermistor–LFP", "#D55E00", "s"),
         ("frac_af_lfp", "airflow–LFP", "#CC79A7", "^")]
SENSORS = [("thermistor", "thermistor", "#000000", "o"),
           ("airflow", "airflow (upward peaks — likely 2 per breath)", "#E69F00", "s"),
           ("lfp", "LFP", "#009E73", "^")]
OFFSETS = [-0.2, 0, 0.2]  # horizontal shift so the three markers do not overlap

# Recording order and tick labels, shared by both figures
agree = pd.read_csv(RESULTS / "agreement_sessions.csv", dtype={"session": str})
agree["recording"] = agree["subject"] + "/" + agree["session"]
agree["label"] = agree["subject"] + "\n" + agree["session"].str[5:10]  # MM-DD
# Two recordings can share mouse and date: add the session number to tell them apart
dup = agree["label"].duplicated(keep=False)
agree.loc[dup, "label"] += "\n#" + agree.loc[dup, "session"].str[-3:]
x = range(len(agree))


def new_figure():
    fig, ax = plt.subplots(figsize=(13.33, 7.5))  # 16:9
    for i in x:
        if i % 2:  # faint separators help the eye group markers by recording
            ax.axvline(i - 0.5, color="0.92", lw=1, zorder=0)
            ax.axvline(i + 0.5, color="0.92", lw=1, zorder=0)
    return fig, ax


def finish(fig, ax, labels, title, ylabel, filename, ncol):
    ax.set_xticks(list(x), labels)
    ax.set_xlim(-0.5, len(agree) - 0.5)
    ax.set_title(title, pad=50)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("recording (mouse, date)")
    # Legend sits between title and plot, so it can never cover a point
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)
    print(OUT / filename)


# --- Figure 1: fraction of windows above chance --------------------------------
fig, ax = new_figure()
for (col, name, color, marker), dx in zip(PAIRS, OFFSETS):
    ax.plot([i + dx for i in x], agree[col], marker, color=color, ms=11, ls="none", label=name)
ax.axhline(0.05, color="0.3", ls="--", lw=1.5, label="expected by luck (5%)")
ax.set_ylim(-0.03, 1.02)
labels = [lab + ("\nre-ref" if r else "") for lab, r in zip(agree["label"], agree["lfp_reref"])]
finish(fig, ax, labels, "Sensor agreement above chance, 10 recordings, 6 mice",
       "fraction of 5-s windows above chance95", "agreement_frac.png", ncol=4)

# --- Figure 2: breaths per second by sensor ------------------------------------
rates = pd.read_csv(RESULTS / "breathing_rate" / "rates_per_session.csv")
# One row per recording, one column per sensor, in the same order as figure 1
wide = rates.pivot(index="recording", columns="sensor", values="breaths_per_s")
wide = wide.loc[agree["recording"]]

fig, ax = new_figure()
for (col, name, color, marker), dx in zip(SENSORS, OFFSETS):
    ax.plot([i + dx for i in x], wide[col], marker, color=color, ms=11, ls="none", label=name)
ax.set_ylim(0, wide.max().max() * 1.15)

m2 = list(agree["subject"]).index("M2")
ax.annotate("M2 LFP ≈ noise", xy=(m2 + OFFSETS[2], wide["lfp"].iloc[m2]),
            xytext=(14, 8), textcoords="offset points", fontsize=12,
            arrowprops={"arrowstyle": "-", "color": "0.4"})
finish(fig, ax, list(agree["label"]), "Breaths per second by sensor (peak detection)",
       "breaths per second", "breaths_per_s.png", ncol=3)
