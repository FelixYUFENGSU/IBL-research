"""Train transformer v0 (no corruption augmentation) and evaluate it like the baselines.

1. SANITY CHECK: train on 200 windows from ONE M1 recording; the loss must go close to 0 (the model can
   at least memorize). If it does not, we stop: something is broken.
2. Train on the TRAIN windows (each window gets a random masked sensor among the AVAILABLE ones),
   validate on VAL (every window with every available sensor masked), early stopping on validation loss
   (patience 5), best checkpoint -> processed/models/v0.pt.
3. Evaluate on TEST like 07 (ibl.evaluate.evaluate_test) and with ibl.injection.evaluate_injection.

Loss: mean of 1 - cos(pred - true) over SCORABLE target samples only (target quality OK, not in a pause,
and for the thermistor target also target_conf_1s True).

Outputs: processed/models/v0.pt, results/masked_model/train_log_v0.csv/.png, v0_results.csv, injection_v0.csv
Run from the repo root:  uv run python scripts/maskedSensor/09_train.py
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ibl.evaluate import evaluate_test
from ibl.injection import evaluate_injection
from ibl.model import MaskedPhaseTransformer, get_device, make_inputs, make_predict_fn, phase_loss

ROOT = Path(__file__).resolve().parents[2]
PROC, RES = ROOT / "processed", ROOT / "results" / "masked_model"
(PROC / "models").mkdir(exist_ok=True)
device = get_device()
torch.manual_seed(0); np.random.seed(0)
print("device:", device)


def load_windows(split, select=None):
    """Window arrays as torch tensors on the device (optionally only the windows in `select`)."""
    w = np.load(PROC / f"windows_{split}.npz")
    sel = slice(None) if select is None else select
    t = lambda k, dt=None: torch.as_tensor(w[k][sel], dtype=dt, device=device)
    return dict(x=t("x", torch.float32), cos=t("cos", torch.float32), sin=t("sin", torch.float32), quality=t("quality"),
                pause=t("pause"), conf1=t("target_conf_1s"), missing=t("missing")), w


def batch_loss(model, d, idx, target):
    """Loss for windows `idx` with sensor `target` (B,) masked."""
    inp = make_inputs(d["x"][idx], d["quality"][idx], d["missing"][idx], target)
    tgt = target[:, None, None].expand(-1, 400, 1)
    tc, ts = d["cos"][idx].gather(2, tgt)[..., 0], d["sin"][idx].gather(2, tgt)[..., 0]
    # Scorable target samples: target quality OK, not in a pause, and (thermistor only) target_conf_1s True.
    mask = d["quality"][idx].gather(2, tgt)[..., 0] & ~d["pause"][idx]
    mask = mask & (d["conf1"][idx] | (target != 0)[:, None])
    return phase_loss(model(inp), tc, ts, mask)


def random_targets(d, idx):
    """A random AVAILABLE (not missing) sensor to mask for each window."""
    return torch.multinomial((~d["missing"][idx]).float(), 1)[:, 0]


@torch.no_grad()
def val_loss(model, d, bs=512):
    """Mean loss over all windows, each with every available sensor masked in turn."""
    model.eval()
    tot, n = 0.0, 0
    for t in range(3):
        ok = (~d["missing"][:, t]).nonzero()[:, 0]
        for i in range(0, len(ok), bs):
            idx = ok[i:i + bs]
            tot += batch_loss(model, d, idx, torch.full_like(idx, t)).item() * len(idx); n += len(idx)
    return tot / n


# ---------------- 1. sanity check: memorize 200 windows of one M1 recording ----------------
if "--skip-sanity" not in sys.argv:
    w0 = np.load(PROC / "windows_train.npz")
    rec = list(w0["recordings"]).index("M1/2026-06-18_16-25-09_001")
    cand = np.where(w0["rec_id"] == rec)[0]
    pick = np.sort(np.random.default_rng(0).choice(cand, 200, replace=False))
    d, _ = load_windows("train", pick)
    sane = MaskedPhaseTransformer(dropout=0.0).to(device)                  # no dropout while memorizing
    opt = torch.optim.Adam(sane.parameters(), lr=1e-3)
    items = torch.stack(torch.meshgrid(torch.arange(200, device=device), torch.arange(3, device=device), indexing="ij"), -1).reshape(-1, 2)
    items = items[~d["missing"][items[:, 0], items[:, 1]]]                  # (window, masked sensor) pairs: 600
    t0 = time.time()
    for ep in range(1, 601):
        sane.train()
        perm = items[torch.randperm(len(items), device=device)]
        losses = []
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            loss = batch_loss(sane, d, b[:, 0], b[:, 1])
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        if ep % 25 == 0 or ep == 1:
            print(f"  sanity epoch {ep:3d}  loss {np.mean(losses):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if np.mean(losses) < 0.02:
            break
    final = float(np.mean(losses))
    print(f"SANITY CHECK: final training loss {final:.4f} after {ep} epochs (start ~1.0; 0 = perfect memorization)")
    if final > 0.1:
        sys.exit("Sanity check FAILED: the model cannot even memorize 200 windows. Stopping.")
    del d, sane, opt

# ---------------- 2. train on TRAIN, validate on VAL ----------------
dtr, _ = load_windows("train")
dva, _ = load_windows("val")
model = MaskedPhaseTransformer(dropout=0.1).to(device)
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
best, bad, log = np.inf, 0, []
N = len(dtr["x"])
t0 = time.time()
for epoch in range(1, 61):
    model.train()
    perm = torch.randperm(N, device=device)
    losses = []
    for i in range(0, N, 64):
        idx = perm[i:i + 64]
        loss = batch_loss(model, dtr, idx, random_targets(dtr, idx))
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    tr, va = float(np.mean(losses)), val_loss(model, dva)
    log.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
    pd.DataFrame(log).to_csv(RES / "train_log_v0.csv", index=False)
    improved = va < best
    if improved:                                                            # keep the best checkpoint
        best, bad = va, 0
        torch.save({"state_dict": model.state_dict(), "config": dict(d=64, layers=4, heads=4, dropout=0.1), "val_loss": va,
                    "epoch": epoch}, PROC / "models" / "v0.pt")
    else:
        bad += 1
    print(f"epoch {epoch:2d}  train {tr:.4f}  val {va:.4f} {'*' if improved else ''}  ({time.time() - t0:.0f}s)", flush=True)
    if bad >= 5:                                                            # early stopping, patience 5
        print("early stopping")
        break

lg = pd.DataFrame(log)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(lg.epoch, lg.train_loss, "o-", label="train"); ax.plot(lg.epoch, lg.val_loss, "o-", label="validation")
ax.set_xlabel("epoch"); ax.set_ylabel("loss = mean(1 - cos(pred - true))"); ax.legend(); ax.set_title("transformer v0 training")
fig.tight_layout(); fig.savefig(RES / "train_log_v0.png", dpi=100)

# ---------------- 3. evaluate the best checkpoint on TEST ----------------
ck = torch.load(PROC / "models" / "v0.pt", map_location=device)
model.load_state_dict(ck["state_dict"])
print(f"best epoch {ck['epoch']} (val loss {ck['val_loss']:.4f}); evaluating on test")
predict_fn = make_predict_fn(model, device)
df = evaluate_test(predict_fn)
df.to_csv(RES / "v0_results.csv", index=False)
evaluate_injection(predict_fn).to_csv(RES / "injection_v0.csv", index=False)
pd.set_option("display.width", 250)
print(df[(df.recording == "ALL") & (df.target_filter.isin(["conf1s", "none"]))].drop(columns=["recording", "n_samples"]).to_string(index=False))
