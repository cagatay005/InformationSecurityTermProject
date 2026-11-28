"""VAE feature selection (Frimpong et al., 2025, Alg. 2).

Paper settings: latent dimension 32, 50 epochs, batch 128, Adam lr 0.001.
Loss = reconstruction MSE + KL(q(z|x) || N(0, I)), reparameterisation trick.
Importance of latent dimension i: Imp[i] = Var(mu_i) + mean(exp(log sigma_i))  (Alg. 2, step 3).
Selected features = mu restricted to the top-k important dimensions (k = 16, our assumption).
Encoder/decoder: 64 -> 128 -> (32, 32) and 32 -> 128 -> 64 ("lightweight", sizes our assumption).
Trained only on the fit part of the training split; early stopping on the validation part;
each epoch draws up to 200k training rows (compute budget).
"""
import time
import numpy as np
import torch
import torch.nn as nn

LATENT, TOP_K, HIDDEN = 32, 16, 128


class VAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, HIDDEN), nn.ReLU())
        self.mu = nn.Linear(HIDDEN, LATENT)
        self.logvar = nn.Linear(HIDDEN, LATENT)
        self.dec = nn.Sequential(nn.Linear(LATENT, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, d))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def loss(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        rec = ((self.dec(z) - x) ** 2).sum(1).mean()
        kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
        return rec + kl


def fit_select(Z, fit_rows, val_rows, seed, epochs=50, batch=128, lr=1e-3, per_epoch=200_000,
               patience=5, log=print, device="cuda"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu0, sd0 = Z[fit_rows].mean(0), Z[fit_rows].std(0) + 1e-6
    norm = lambda a: torch.from_numpy(((a - mu0) / sd0).astype(np.float32)).to(device)
    Xf, Xv = norm(Z[fit_rows]), norm(Z[val_rows[:50_000]])
    model = VAE(Z.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad, hist = np.inf, 0, []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        t0 = time.time(); model.train()
        pick = torch.from_numpy(rng.choice(len(Xf), min(per_epoch, len(Xf)), replace=False)).to(device)
        tot = 0.0
        for i in range(0, len(pick), batch):
            x = Xf[pick[i:i + batch]]
            loss = model.loss(x); opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([model.loss(Xv[i:i + 8192]).item() for i in range(0, len(Xv), 8192)]))
        if not np.isfinite(vl):
            raise ValueError("VAE dogrulama kaybi NaN/inf - girdi verisini kontrol et")
        hist.append((ep, tot / len(pick), vl))
        log(f"    VAE epoch {ep + 1:2d}  train={tot / len(pick):.4f}  val={vl:.4f}  ({time.time() - t0:.1f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"    erken durdurma: {patience} epoch iyilesme yok"); break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        mu_f, lv_f = model.encode(Xf)
        imp = (mu_f.var(0) + torch.exp(0.5 * lv_f).mean(0)).cpu().numpy()   # Var(mu) + mean(sigma)
    top = np.sort(np.argsort(-imp)[:TOP_K])

    def transform(A):
        out, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(A), 65536):
                out.append(model.encode(norm(A[i:i + 65536]))[0][:, top].cpu().numpy())
        return np.concatenate(out), (time.time() - t0) / max(len(A), 1) * 1000

    return transform, dict(epochs_run=len(hist), best_val_loss=float(best), history=hist,
                           importance=imp.tolist(), selected=top.tolist(), latent=LATENT, top_k=TOP_K)
