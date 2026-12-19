"""Compare chance, fixed-lag baseline (07), rate baseline (07b), transformer v0 (09), and the oracle.

Test table: per target x per-sample noise type x test recording -> results/masked_model/comparison_v0.csv
Injection : tolerance curves of all models (+ "oracle (perfect detection)": the fixed-lag baseline that
            knows EXACTLY which samples are corrupted) -> comparison_v0_injection.png (all test recordings
            pooled) and ..._M3.png / ..._M6.png per test recording; numbers in comparison_v0_injection.csv.
Run from the repo root:  uv run python scripts/maskedSensor/10_compare.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ibl.baseline import learn_offsets, make_oracle_predict_fn
from ibl.injection import evaluate_injection

ROOT = Path(__file__).resolve().parents[2]
PROC, RES = ROOT / "processed", ROOT / "results" / "masked_model"
MODELS = {"baseline (fixed lag)": ("baseline_results.csv", "injection_baseline.csv"),
          "rate baseline": ("baseline_rate_results.csv", "injection_rate.csv"),
          "transformer v0": ("v0_results.csv", "injection_v0.csv")}

# ---------- oracle on the injection test ----------
offset = learn_offsets(PROC, json.load(open(PROC / "splits.json"))["train"])
oracle = evaluate_injection(make_oracle_predict_fn(offset))
oracle.to_csv(RES / "injection_oracle.csv", index=False)

# ---------- test-set comparison table ----------
long = []
for name, (test_csv, _) in MODELS.items():
    d = pd.read_csv(RES / test_csv)
    # thermistor: scored only where target_conf_1s is True; airflow / LFP: no trust filter.
    d = d[((d.target == "thermistor") & (d.target_filter == "conf1s")) | ((d.target != "thermistor") & (d.target_filter == "none"))]
    long.append(d.assign(model=name))
    if name.startswith("baseline"):                          # chance level (identical for every model's samples)
        long.append(d.assign(model="chance", median_abs_err_deg=d.chance_median_abs_err_deg, plv=d.chance_plv))
cmp = pd.concat(long)[["target", "recording", "noise_type", "model", "n_samples", "median_abs_err_deg", "plv"]]
cmp.to_csv(RES / "comparison_v0.csv", index=False)
order = ["chance"] + list(MODELS)
pd.set_option("display.width", 250)
for rec in ["ALL", "M3/2026-07-22_15-13-00_000", "M6/2026-08-05_16-44-36_000"]:
    sub = cmp[cmp.recording == rec]
    wide = sub.pivot_table(index=["target", "noise_type"], columns="model", values=["median_abs_err_deg", "plv"])
    wide = wide.reindex(columns=pd.MultiIndex.from_product([["median_abs_err_deg", "plv"], order]))
    print(f"\n=== test: {rec}  (median abs error deg | PLV) ===")
    print(wide.round(2).to_string())
same_n = cmp[cmp.model != "chance"].groupby(["target", "recording", "noise_type"]).n_samples.nunique().max()
print("\nsame number of scored samples for every model:", same_n == 1)

# ---------- injection comparison ----------
inj = pd.concat([pd.read_csv(RES / f).assign(model=n) for n, (_, f) in MODELS.items()]
                + [oracle.assign(model="oracle (perfect detection)")])
inj.to_csv(RES / "comparison_v0_injection.csv", index=False)
colors = {"baseline (fixed lag)": "tab:blue", "rate baseline": "tab:orange", "transformer v0": "tab:green",
          "oracle (perfect detection)": "k"}
types = ["flatline", "real_artifact", "noise_std1", "noise_std3", "hold"]
for rec, suffix in [("ALL", ""), ("M3/2026-07-22_15-13-00_000", "_M3"), ("M6/2026-08-05_16-44-36_000", "_M6")]:
    fig, axes = plt.subplots(len(types), 3, figsize=(14, 3 * len(types)), sharex=True)
    for r, ty in enumerate(types):
        for c, target in enumerate(["thermistor", "airflow", "lfp"]):
            ax = axes[r, c]
            for m, col in colors.items():
                d = inj[(inj.model == m) & (inj.recording == rec) & (inj.target == target) & (inj.region == "stretch")]
                a = d[d.type == ty].sort_values("L_s"); cl = d[d.type == "clean"].sort_values("L_s")
                ax.plot(a.L_s, a.median_abs_err_deg, "o-", color=col, label=m, ms=4)
                ax.plot(cl.L_s, cl.median_abs_err_deg, "--", color=col, lw=0.8, alpha=0.7)   # same model, no corruption
            ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels([0.5, 1, 2, 4])
            ax.set_title(f"{target}: {ty}", fontsize=9)
            if c == 0:
                ax.set_ylabel("median abs error (deg)")
            if r == len(types) - 1:
                ax.set_xlabel("corrupted length L (s)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Tolerance to one corrupted visible sensor, error INSIDE the corrupted stretch "
                 f"({'all test recordings' if rec == 'ALL' else rec}); dashed = same model, no corruption", y=1.0)
    fig.tight_layout()
    fig.savefig(RES / f"comparison_v0_injection{suffix}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    print("saved", RES / f"comparison_v0_injection{suffix}.png")

# Compact numbers: L = 1 s, inside the stretch, per recording.
for rec in ["ALL", "M3/2026-07-22_15-13-00_000", "M6/2026-08-05_16-44-36_000"]:
    s = inj[(inj.recording == rec) & (inj.region == "stretch") & (inj.L_s == 1)]
    print(f"\n=== injection, inside stretch, L = 1 s: {rec} (median abs error deg) ===")
    print(s.pivot_table(index=["target", "type"], columns="model", values="median_abs_err_deg").reindex(columns=list(colors)).to_string())
