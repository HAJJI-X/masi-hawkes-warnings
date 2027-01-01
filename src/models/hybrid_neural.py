"""Daily neural background + optional exponential event kernel.

Day-ahead P(L_t > u_L) with a complementary log-log link:

  mu_t = softplus(f_theta(x_{t-1})) + eps
  eta_t = mu_t + A_L * S_L,t + A_R * S_R,t
  p_t = 1 - exp(-eta_t)

S_j is a unit-mass exponential recursion on past indicators.
Neural-only sets A_L = A_R = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def build_channels(
    r: np.ndarray,
    window: int = 20,
) -> np.ndarray:
    """Causal channels at each session s: [r, |r|, log vol state]. Shape (n, 3)."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = r
    out[:, 1] = np.abs(r)
    for s in range(n):
        if s + 1 < window:
            out[s, 2] = np.nan
            continue
        block = r[s + 1 - window : s + 1]
        rms = float(np.sqrt(np.mean(block * block) + 1e-12))
        out[s, 2] = np.log(rms + 1e-8)
    return out


def build_summaries(r: np.ndarray) -> np.ndarray:
    """Trailing summaries available after close s: sum5, sum20, rms60. Shape (n, 3)."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    out = np.full((n, 3), np.nan, dtype=np.float64)
    for s in range(n):
        if s + 1 >= 5:
            out[s, 0] = float(np.sum(r[s + 1 - 5 : s + 1]))
        if s + 1 >= 20:
            out[s, 1] = float(np.sum(r[s + 1 - 20 : s + 1]))
        if s + 1 >= 60:
            block = r[s + 1 - 60 : s + 1]
            out[s, 2] = float(np.sqrt(np.mean(block * block)))
    return out


def event_states(
    y_L: np.ndarray,
    y_R: np.ndarray,
    half_life: float,
) -> tuple[np.ndarray, np.ndarray]:
    """S_j,t from past events only. After day t contributes to S_{t+1}."""
    y_L = np.asarray(y_L, dtype=float)
    y_R = np.asarray(y_R, dtype=float)
    n = len(y_L)
    rho = float(np.exp(-np.log(2.0) / max(half_life, 1e-6)))
    s_L = np.zeros(n, dtype=np.float64)
    s_R = np.zeros(n, dtype=np.float64)
    state_L = 0.0
    state_R = 0.0
    for t in range(n):
        s_L[t] = state_L
        s_R[t] = state_R
        state_L = rho * state_L + (1.0 - rho) * y_L[t]
        state_R = rho * state_R + (1.0 - rho) * y_R[t]
    return s_L, s_R


def event_states_torch(y, half_life):
    """Differentiable version of event_states for one tail.

    S_t = sum_{k>=1} (1 - rho) rho^(k-1) y_{t-k}, computed as a causal FFT
    convolution so the half life gets a gradient. y is a 1-d float64 tensor.
    """
    import torch

    n = y.shape[0]
    rho = torch.exp(-np.log(2.0) / half_life)
    k = torch.arange(n, dtype=y.dtype, device=y.device)
    w = (1.0 - rho) * rho ** k  # weight for lag k + 1
    m = 2 * n
    c = torch.fft.irfft(torch.fft.rfft(y, m) * torch.fft.rfft(w, m), m)[:n]
    return torch.cat([torch.zeros(1, dtype=y.dtype, device=y.device), c[:-1]])


@dataclass
class HybridConfig:
    backbone: str = "mlp"  # mlp | gru | transformer | scalar
    hidden: int = 32
    seq_len: int = 20
    use_kernel: bool = True
    loss_only_kernel: bool = True
    epochs: int = 120
    lr: float = 1e-3
    weight_decay: float = 1e-3
    seed: int = 17
    device: str = "cpu"
    # Kernel parameters get their own step size. At lr=1e-3 a hundred Adam steps
    # move them about 0.1 in logit space, so they would stay near their start.
    kernel_lr: float = 0.05
    # Last share of training origins used to pick the epoch (early stopping).
    val_frac: float = 0.2
    # Stop after this many epochs without a better validation loss. None runs
    # every epoch and keeps the best one.
    patience: int | None = None
    # False keeps the kernel half life at its starting value (10 sessions). Ablation only.
    learn_half_life: bool = True


def _torch_model(cfg: HybridConfig, n_flat: int, n_sum: int):
    import torch
    import torch.nn as nn

    class ScalarBackbone(nn.Module):
        """Parametric background: learned intercept only (kernel-only ablation)."""

        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))

        def forward(self, seq, summaries):
            b = seq.shape[0]
            return self.bias.expand(b)

    class MLPBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_flat + n_sum, cfg.hidden),
                nn.ReLU(),
                nn.Linear(cfg.hidden, 1),
            )

        def forward(self, seq, summaries):
            x = torch.cat([seq.reshape(seq.shape[0], -1), summaries], dim=-1)
            return self.net(x).squeeze(-1)

    class GRUBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_size=3, hidden_size=cfg.hidden, batch_first=True)
            self.head = nn.Linear(cfg.hidden + n_sum, 1)

        def forward(self, seq, summaries):
            out, _ = self.gru(seq)
            h = out[:, -1, :]
            x = torch.cat([h, summaries], dim=-1)
            return self.head(x).squeeze(-1)

    class TransformerBackbone(nn.Module):
        """One encoder layer over the input window. The head must stay the last
        module so the bias init below finds its bias."""

        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.zeros(1, cfg.seq_len, cfg.hidden))
            self.proj = nn.Linear(3, cfg.hidden)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.hidden, nhead=2, dim_feedforward=2 * cfg.hidden,
                dropout=0.1, batch_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.head = nn.Linear(cfg.hidden + n_sum, 1)

        def forward(self, seq, summaries):
            h = self.enc(self.proj(seq) + self.pos)[:, -1, :]
            return self.head(torch.cat([h, summaries], dim=-1)).squeeze(-1)

    if cfg.backbone == "scalar":
        return ScalarBackbone()
    if cfg.backbone == "gru":
        return GRUBackbone()
    if cfg.backbone == "transformer":
        return TransformerBackbone()
    return MLPBackbone()


def fit_predict_hybrid(
    r: np.ndarray,
    y_L: np.ndarray,
    y_R: np.ndarray,
    train_end: int,
    test_start: int,
    cfg: HybridConfig | None = None,
) -> dict[str, Any]:
    """
    Fit on [0, train_end), score days in [test_start, n).
    Features for day t use sessions through t-1 only.
    """
    import torch
    import torch.nn as nn

    cfg = cfg or HybridConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    r = np.asarray(r, dtype=float)
    y_L = np.asarray(y_L, dtype=float)
    y_R = np.asarray(y_R, dtype=float)
    n = len(r)
    L = cfg.seq_len
    channels = build_channels(r)
    summaries = build_summaries(r)

    # valid forecast origins: need full seq ending at t-1 and finite summaries at t-1
    origins = []
    for t in range(max(L, 60), n):
        if not np.isfinite(summaries[t - 1]).all():
            continue
        if not np.isfinite(channels[t - L : t]).all():
            continue
        origins.append(t)
    origins = np.asarray(origins, dtype=int)

    train_all = origins[(origins < train_end)]
    test_idx = origins[(origins >= test_start)]
    n_val = int(round(cfg.val_frac * len(train_all)))
    train_idx = train_all[: len(train_all) - n_val] if n_val > 0 else train_all
    val_idx = train_all[len(train_all) - n_val :] if n_val > 0 else train_all[:0]
    if len(train_idx) < 50 or len(test_idx) < 20:
        raise ValueError(f"too few rows: train={len(train_idx)} test={len(test_idx)}")

    def pack(idxs: np.ndarray):
        seq = np.stack([channels[t - L : t] for t in idxs])  # (B, L, 3)
        summ = np.stack([summaries[t - 1] for t in idxs])
        y = y_L[idxs]
        return seq.astype(np.float32), summ.astype(np.float32), y.astype(np.float32)

    seq_tr, sum_tr, y_tr = pack(train_idx)
    seq_te, sum_te, y_te = pack(test_idx)
    if len(val_idx):
        seq_va, sum_va, y_va = pack(val_idx)

    # scale on train only
    seq_mu = seq_tr.mean(axis=(0, 1), keepdims=True)
    seq_sd = seq_tr.std(axis=(0, 1), keepdims=True)
    seq_sd = np.where(seq_sd < 1e-8, 1.0, seq_sd)
    sum_mu = sum_tr.mean(axis=0, keepdims=True)
    sum_sd = sum_tr.std(axis=0, keepdims=True)
    sum_sd = np.where(sum_sd < 1e-8, 1.0, sum_sd)

    seq_tr = (seq_tr - seq_mu) / seq_sd
    seq_te = (seq_te - seq_mu) / seq_sd
    sum_tr = (sum_tr - sum_mu) / sum_sd
    sum_te = (sum_te - sum_mu) / sum_sd
    if len(val_idx):
        seq_va = (seq_va - seq_mu) / seq_sd
        sum_va = (sum_va - sum_mu) / sum_sd

    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = _torch_model(cfg, n_flat=L * 3, n_sum=3).to(device)

    # Kernel parameters are unconstrained: H = 2 + 58 * sigmoid(b_H) keeps the half life in [2, 60],
    # and the amplitudes pass through sigmoids. b_H starts at the value that gives H = 10.
    b_H = nn.Parameter(torch.tensor(0.0, device=device))
    with torch.no_grad():
        b_H.copy_(torch.logit(torch.tensor(8.0 / 58.0)))
    v = nn.Parameter(torch.tensor(-3.0, device=device))
    w = nn.Parameter(torch.tensor(2.0, device=device))  # favor loss side

    # start the output bias at the training event rate
    p_bar = float(np.clip(y_tr.mean(), 1e-4, 1 - 1e-4))
    target_mu = -np.log(1.0 - p_bar)
    # softplus(x) ≈ target_mu => x ≈ log(exp(target_mu)-1)
    bias0 = float(np.log(np.expm1(target_mu) + 1e-8))
    with torch.no_grad():
        last = list(model.parameters())[-1]
        if last.ndim == 0:
            last.fill_(bias0)
        elif last.ndim == 1:
            last.fill_(bias0)
        else:
            last.zero_()
            if last.shape[0] == 1:
                last[0].fill_(bias0)

    params = list(model.parameters())
    groups = [{"params": list(model.parameters()), "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if cfg.use_kernel:
        kparams = [b_H, v, w] if cfg.learn_half_life else [v, w]
        params = params + kparams
        groups.append({"params": kparams, "lr": cfg.kernel_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    yL_t = torch.from_numpy(y_L).to(device=device, dtype=torch.float64)
    yR_t = torch.from_numpy(y_R).to(device=device, dtype=torch.float64)

    Xt = torch.from_numpy(seq_tr).to(device)
    St = torch.from_numpy(sum_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)

    def amplitudes():
        if not cfg.use_kernel:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        a_tot = 0.95 * torch.sigmoid(v)
        if cfg.loss_only_kernel:
            return a_tot, torch.tensor(0.0, device=device)
        share = torch.sigmoid(w)
        return a_tot * share, a_tot * (1.0 - share)

    def half_life():
        return 2.0 + 58.0 * torch.sigmoid(b_H)

    def nll_batch(seq_b, sum_b, y_b, idxs: np.ndarray):
        f = model(seq_b, sum_b)
        mu = torch.nn.functional.softplus(f) + 1e-8
        a_L, a_R = amplitudes()
        if cfg.use_kernel:
            H = half_life().to(torch.float64)
            ii = torch.from_numpy(np.asarray(idxs)).to(device)
            sL = event_states_torch(yL_t, H)[ii].float()
            sR = event_states_torch(yR_t, H)[ii].float()
            eta = mu + a_L * sL + a_R * sR
        else:
            eta = mu
        # log p = log(1-exp(-eta)) = log(-expm1(-eta)); log(1-p) = -eta
        log1m = -eta
        # clamp must act on 1 - exp(-eta), not on expm1 (which is negative)
        logp = torch.log((-torch.expm1(-eta)).clamp(min=1e-12))
        nll = -(y_b * logp + (1.0 - y_b) * log1m).mean()
        return nll, eta

    if len(val_idx):
        Xva = torch.from_numpy(seq_va).to(device)
        Sva = torch.from_numpy(sum_va).to(device)
        yva = torch.from_numpy(y_va).to(device)

    # Validation below runs in train mode, so the Transformer sees dropout there. The paper's results
    # were produced this way (see PROTOCOL.md); the GRU and scalar arms have no dropout.
    model.train()
    best = None
    best_loss = float("inf")
    best_epoch = -1
    for epoch in range(cfg.epochs):
        opt.zero_grad()
        loss, _ = nll_batch(Xt, St, yt, train_idx)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if len(val_idx):
            with torch.no_grad():
                cur = float(nll_batch(Xva, Sva, yva, val_idx)[0].cpu())
        else:
            cur = float(loss.detach().cpu())
        if cur < best_loss:
            best_loss = cur
            best_epoch = epoch
            best = {
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "b_H": b_H.detach().cpu().clone(),
                "v": v.detach().cpu().clone(),
                "w": w.detach().cpu().clone(),
            }
        elif cfg.patience is not None and epoch - best_epoch > cfg.patience:
            break

    if best is not None:
        model.load_state_dict(best["model"])
        b_H.data.copy_(best["b_H"].to(device))
        v.data.copy_(best["v"].to(device))
        w.data.copy_(best["w"].to(device))

    model.eval()
    with torch.no_grad():
        Xv = torch.from_numpy(seq_te).to(device)
        Sv = torch.from_numpy(sum_te).to(device)
        yv = torch.from_numpy(y_te).to(device)
        _, eta = nll_batch(Xv, Sv, yv, test_idx)
        p = (1.0 - torch.exp(-eta)).clamp(1e-6, 1 - 1e-6).cpu().numpy()

    y_np = y_te
    brier = float(np.mean((p - y_np) ** 2))
    log_score = float(-np.mean(y_np * np.log(p) + (1.0 - y_np) * np.log(1.0 - p)))
    a_L, a_R = amplitudes()
    return {
        "device": str(device),
        "backbone": cfg.backbone,
        "use_kernel": cfg.use_kernel,
        "loss_only_kernel": cfg.loss_only_kernel,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "epochs": cfg.epochs,
        "best_epoch": best_epoch,
        "n_val": int(len(val_idx)),
        "best_val_nll": best_loss,
        "brier": brier,
        "log_score": log_score,
        "mean_p": float(p.mean()),
        "event_rate_test": float(y_np.mean()),
        "half_life": float(half_life().detach().cpu()) if cfg.use_kernel else None,
        "A_L": float(a_L.detach().cpu()) if cfg.use_kernel else 0.0,
        "A_R": float(a_R.detach().cpu()) if cfg.use_kernel else 0.0,
        "p": p,
        "y": y_np,
        "test_idx": test_idx,
    }
