"""Transformer v0: predict the phase of a MASKED breathing sensor from the other sensors.

Input per time step (400 steps = 4 s at 100 Hz), 12 channels:
  x (3)       normalized signals, the masked sensor set to 0
  onehot (3)  which sensor is masked
  quality (3) input quality flags (masked and missing sensors set to 0)
  missing (3) which sensors do not exist in this recording
Output per time step: (cos, sin) of the masked sensor's phase, normalised to unit length.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device():
    """Apple GPU (MPS) if available, else CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_inputs(x, quality, missing, target):
    """Build the (B, 12, 400) model input from x (B,400,3), quality (B,400,3) bool, missing (B,3) bool, target (B,) long."""
    onehot = F.one_hot(target, 3).float()                                   # (B, 3) which sensor is masked
    keep = (1 - onehot) * (1 - missing.float())                             # 1 where the sensor is visible and exists
    T = x.shape[1]
    x_in = x * (1 - onehot)[:, None, :]                                     # masked sensor -> 0
    q_in = quality.float() * keep[:, None, :]                               # flags for masked / missing sensors -> 0
    inp = torch.cat([x_in, onehot[:, None, :].expand(-1, T, -1), q_in,
                     missing.float()[:, None, :].expand(-1, T, -1)], dim=-1)    # (B, 400, 12)
    return inp.transpose(1, 2).contiguous()                                 # Conv1d wants (B, channels, time)


class MaskedPhaseTransformer(nn.Module):
    def __init__(self, d=64, layers=4, heads=4, dropout=0.1, patch=10, T=400, stem=32, ff=256):
        super().__init__()
        self.patch, self.n_tok = patch, T // patch
        # Conv stem: looks at a few neighbouring samples to build small local features.
        self.stem = nn.Sequential(nn.Conv1d(12, stem, kernel_size=5, padding=2), nn.GELU())
        # Patches of 10 samples (0.1 s) -> 40 tokens; each token is its patch of stem features, projected to d.
        self.proj = nn.Linear(stem * patch, d)
        self.pos = nn.Parameter(torch.randn(1, self.n_tok, d) * 0.02)       # learned position embedding
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, patch * 2)                                 # each token predicts its 10 samples x (cos, sin)

    def forward(self, inp):                                                 # inp (B, 12, 400)
        h = self.stem(inp)                                                  # (B, stem, 400)
        B, C, T = h.shape
        h = h.reshape(B, C, self.n_tok, self.patch).permute(0, 2, 1, 3).reshape(B, self.n_tok, C * self.patch)
        h = self.encoder(self.proj(h) + self.pos)                           # (B, 40, d)
        out = self.head(h).reshape(B, self.n_tok, self.patch, 2).reshape(B, T, 2)
        return F.normalize(out, dim=-1, eps=1e-6)                           # each (cos, sin) pair -> unit length


def phase_loss(pred, true_cos, true_sin, mask):
    """Mean of 1 - cos(pred - true) over the scorable samples (mask). 0 = perfect, 1 = 90 deg off, 2 = opposite."""
    cos_diff = pred[..., 0] * true_cos + pred[..., 1] * true_sin            # cos(pred - true) for unit vectors
    m = mask.float()
    return ((1 - cos_diff) * m).sum() / m.sum().clamp(min=1)


def make_predict_fn(model, device, batch_size=512):
    """predict_fn(batch) -> (B, 400) predicted angles in radians (works with ibl.evaluate / ibl.injection)."""
    @torch.no_grad()
    def predict_fn(batch):
        model.eval()
        out = []
        for i in range(0, len(batch["x"]), batch_size):
            sl = slice(i, i + batch_size)
            inp = make_inputs(torch.as_tensor(batch["x"][sl], dtype=torch.float32, device=device),
                              torch.as_tensor(batch["quality"][sl], device=device),
                              torch.as_tensor(batch["missing"][sl], device=device),
                              torch.as_tensor(batch["target"][sl], dtype=torch.long, device=device))
            p = model(inp).cpu().numpy()
            out.append(np.arctan2(p[..., 1], p[..., 0]))
        return np.concatenate(out)
    return predict_fn
