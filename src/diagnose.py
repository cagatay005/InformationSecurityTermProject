"""Diagnostics (9 Nov): at which stage of the M1 pipeline is the attack signal lost?

For one seed per dataset and each representation R:
  raw     = numeric per-step features (same 18 / 34 columns the TCN sees, no window)
  roberta = frozen RoBERTa text embedding (768)
  tcn     = self-supervised TCN embedding (64)
  fused   = M1 fusion input to UMAP (832)
  umap    = UMAP output (64), from the M1 cache
we report
  * FEIF AUC   : FEIF (paper settings) fitted on the NORMAL rows of the same 200k fit sample
                 (identical to the pipeline, only the input changes) -> unsupervised ablation
  * probe AUC  : logistic regression and gradient boosting trained WITH labels on the 200k fit
                 rows -> how much attack information R contains at all (diagnostic upper bound,
                 not part of A-CIDS).
Rows are exactly those of the M1 run (cache). Evaluation uses the VALIDATION rows (50k, part of the
training split), never the test set, so any design decision taken from these diagnostics is test-free.
Usage: python -m src.diagnose --datasets ton veremi --seed 0
"""
import argparse, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .common import DATA, EMB, PROCESSED, RESULTS, load_table
from .feif import FEIF
from .pipeline import FEIF_ARGS, frozen_branch
from .sequences import group_and_time, step_features


def zs(A, B):
    m, s = A.mean(0), A.std(0) + 1e-6
    return ((A - m) / s).astype(np.float32), ((B - m) / s).astype(np.float32)


def evaluate(name, Xf, Xt, yf, yt, seed, log):
    Xf, Xt = zs(Xf, Xt); out = dict(dim=int(Xf.shape[1]))
    t0 = time.time()
    forest = FEIF(seed=seed, **FEIF_ARGS).fit(Xf[yf == 0])
    out["feif_auc"] = float(roc_auc_score(yt, forest.score(Xt, chunk=10_000)))
    out["feif_s"] = round(time.time() - t0, 1); t0 = time.time()
    lr = LogisticRegression(max_iter=500).fit(Xf, yf)
    out["probe_logreg_auc"] = float(roc_auc_score(yt, lr.predict_proba(Xt)[:, 1]))
    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xf, yf)
    out["probe_gbdt_auc"] = float(roc_auc_score(yt, hgb.predict_proba(Xt)[:, 1]))
    out["probe_s"] = round(time.time() - t0, 1)
    log(f"  {name:8s} dim={out['dim']:4d}  FEIF AUC={out['feif_auc']:.3f}  "
        f"probe LR={out['probe_logreg_auc']:.3f}  GBDT={out['probe_gbdt_auc']:.3f}  "
        f"({out['feif_s']:.0f}s + {out['probe_s']:.0f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ton", "veremi"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logf = open(RESULTS / "diagnose_log.txt", "a", encoding="utf-8")
    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()
    for ds in a.datasets:
        seed = a.seed
        df = load_table(PROCESSED / ds); y = df["label"].to_numpy().astype(int)
        c = np.load(DATA / "cache" / f"M1_{ds}_seed{seed}_umap.npz")
        fit, test = c["fit"], c["val"]          # 'test' here = validation rows (no test set used)
        yf, yt = y[fit], y[test]
        log(f"== TESHIS {ds} seed {seed}: fit={len(fit):,} (attack {yf.mean():.3f})  val={len(test):,} (attack {yt.mean():.3f})")
        gid, t = group_and_time(df, ds)
        X, _ = step_features(df, ds, gid, t); del df
        rob = frozen_branch("roberta", ds)
        tcn = np.load(EMB / f"tcn_{ds}_seed{seed}.npy", mmap_mode="r")
        reps = {"raw": lambda r: X[r],
                "roberta": rob,
                "tcn": lambda r: np.asarray(tcn[r], dtype=np.float32)}
        res = {}
        for name in ["raw", "roberta", "tcn"]:
            res[name] = evaluate(name, reps[name](fit), reps[name](test), yf, yt, seed, log)
        # fused exactly as the pipeline: z-score per branch (fit stats) / sqrt(dim), concatenate
        parts_f, parts_t = [], []
        for b in ["roberta", "tcn"]:
            A, B = reps[b](fit), reps[b](test)
            m, s, r = A.mean(0), A.std(0) + 1e-6, np.sqrt(A.shape[1])
            parts_f.append((A - m) / s / r); parts_t.append((B - m) / s / r)
        res["fused"] = evaluate("fused", np.concatenate(parts_f, 1), np.concatenate(parts_t, 1), yf, yt, seed, log)
        res["umap"] = evaluate("umap", c["Zfit"], c["Zval"], yf, yt, seed, log)
        run = json.loads((RESULTS / "runs" / f"M1_{ds}_seed{seed}.json").read_text())
        res["full_pipeline_val_auc"] = run["val"]["auc"]
        log(f"  tam M1 (UMAP+VAE+FEIF) dogrulama AUC={res['full_pipeline_val_auc']:.3f}")
        (RESULTS / f"diagnose_{ds}_seed{seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
