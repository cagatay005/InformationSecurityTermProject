"""TCN branch: self-supervised temporal encoder (decision 8 Nov: NO labels).

Architecture (Bai et al., 2018 style; not specified in the paper -> our assumption):
  3 residual blocks, kernel 3, dilations 1-2-4, 64 channels, causal convolutions, dropout 0.1.
  Input per step: standardised numeric features + 1 "valid" flag (0 for left padding).
Objective: next-step prediction inside the window (predict x[j+1] from h[j]), MSE on real steps.
Embedding of a row = hidden state at the last window position (the row itself), 64-d.
Training: only rows of the fit part of the training split (windows built from fit rows only);
early stopping on the validation part (also from the training split). Paper settings: Adam,
lr 0.001, batch 128, max 50 epochs; each epoch draws 200k random windows (compute budget).
"""
import time
import numpy as np
import torch
import torch.nn as nn

from .sequences import K, window_index


class Block(nn.Module):
    def __init__(self, cin, cout, k, d, p=0.1):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(cin, cout, k, dilation=d)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=d)
        self.drop = nn.Dropout(p)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        y = torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0))))
        y = self.drop(y)
        y = torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0))))
        y = self.drop(y)
        return torch.relu(y + self.res(x))


class TCN(nn.Module):
    def __init__(self, n_in, ch=64, k=3, dilations=(1, 2, 4)):
        super().__init__()
        layers, c = [], n_in + 1
        for d in dilations:
            layers.append(Block(c, ch, k, d)); c = ch
        self.net = nn.Sequential(*layers)
        self.head = nn.Conv1d(ch, n_in, 1)

    def forward(self, x, valid):                     # x: (B, K, F), valid: (B, K)
        z = torch.cat([x * valid.unsqueeze(-1), valid.unsqueeze(-1)], -1).transpose(1, 2)
        return self.net(z)                            # (B, ch, K)

    def loss(self, x, valid):
        h = self.forward(x, valid)
        pred = self.head(h[:, :, :-1]).transpose(1, 2)   # predicts steps 1..K-1
        m = (valid[:, :-1] * valid[:, 1:]).unsqueeze(-1)
        return ((pred - x[:, 1:]) ** 2 * m).sum() / (m.sum() * x.shape[-1]).clamp(min=1)


def _gather(Xg, W):
    """Xg: (N, F) tensor on device, W: (B, K) LongTensor with -1 padding."""
    valid = (W >= 0).float()
    return Xg[W.clamp(min=0)] * valid.unsqueeze(-1), valid


def train_and_embed(X, gid, t, fit_rows, val_rows, seed, epochs=50, batch=128, lr=1e-3,
                    per_epoch=200_000, patience=5, log=print, device="cuda"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-6
    Xg = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(device)
    W_fit = torch.from_numpy(window_index(gid, t, fit_rows)).to(device)
    trainval = np.union1d(fit_rows, val_rows)
    W_tv = window_index(gid, t, trainval)
    W_val = torch.from_numpy(W_tv[np.isin(trainval, val_rows)]).to(device)
    model = TCN(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad, hist = np.inf, 0, []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        t0 = time.time(); model.train()
        pick = torch.from_numpy(rng.choice(len(W_fit), min(per_epoch, len(W_fit)), replace=False)).to(device)
        tot = 0.0
        for i in range(0, len(pick), batch):
            x, v = _gather(Xg, W_fit[pick[i:i + batch]])
            loss = model.loss(x, v)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        model.eval(); vl = 0.0
        with torch.no_grad():
            vsel = W_val[:50_000]
            for i in range(0, len(vsel), 4096):
                x, v = _gather(Xg, vsel[i:i + 4096]); vl += model.loss(x, v).item() * len(x)
        vl /= max(len(vsel), 1); tl = tot / len(pick)
        hist.append((ep, tl, vl))
        log(f"    TCN epoch {ep + 1:2d}  train={tl:.4f}  val={vl:.4f}  ({time.time() - t0:.1f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"    erken durdurma: {patience} epoch iyilesme yok"); break
    model.load_state_dict(best_state); model.eval()
    # embeddings for ALL rows, windows built from the full (observed) message history
    W_all = window_index(gid, t, np.arange(len(X)))
    emb = np.empty((len(X), 64), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            x, v = _gather(Xg, torch.from_numpy(W_all[i:i + 16384]).to(device))
            emb[i:i + 16384] = model(x, v)[:, :, -1].float().cpu().numpy()
    per_sample_ms = (time.time() - t0) / len(X) * 1000
    return emb, dict(epochs_run=len(hist), best_val_loss=float(best), history=hist,
                     window=K, inference_ms_per_sample=per_sample_ms)
