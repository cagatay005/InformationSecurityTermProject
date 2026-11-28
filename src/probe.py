"""Supplementary analysis (decision 9 Nov) -- NOT part of A-CIDS; reported separately as such.

For each (experiment, dataset, seed), on exactly the rows of the pipeline run (from its UMAP cache):
 (a) Supervised probe on the FUSED branch features (= the UMAP input of that experiment):
     logistic regression and gradient boosting trained WITH labels on the 200k fit rows;
     threshold = max macro-F1 on the validation rows; metrics on the full test set.
     -> how much attack information the branch combination carries (RoBERTa/TCN/TabLLM effect
        independent of the unsupervised FEIF bottleneck found in the 9 Nov diagnostics).
 (b) Detector check on the UMAP output: our FEIF vs scikit-learn IsolationForest (100 trees,
     256 samples/tree), both fitted on the NORMAL fit rows -> test AUC (verifies our FEIF code).
Nothing here is used to choose any setting of the A-CIDS pipeline.
Usage: python -m src.probe --exp M1 --dataset ton --seeds 0 1 2 3 4
"""
import argparse, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .common import DATA, PROCESSED, RESULTS, load_table
from .feif import FEIF, VERSION as FEIF_VERSION
from .pipeline import (EXPERIMENTS, FEIF_ARGS, Logger, frozen_branch, metrics, tcn_branch,
                       threshold_macro_f1)


def run(exp, ds, seed, df, y, log, check_only=False):
    t_start = time.time()
    c = np.load(DATA / "cache" / f"{exp}_{ds}_seed{seed}_umap.npz")
    fit, val, test = c["fit"], c["val"], c["test"]
    branches = {b: (tcn_branch(ds, seed, df, None, None, log, False) if b == "tcn" else frozen_branch(b, ds))
                for b in EXPERIMENTS[exp]}
    stats = {}
    for b, g in branches.items():
        A = g(fit); stats[b] = (A.mean(0), A.std(0) + 1e-6, np.sqrt(A.shape[1]))

    def fused(rows):
        return np.concatenate([(g(rows) - stats[b][0]) / stats[b][1] / stats[b][2]
                               for b, g in branches.items()], 1).astype(np.float32)

    out = RESULTS / "probes"; out.mkdir(parents=True, exist_ok=True)
    path = out / f"{exp}_{ds}_seed{seed}.json"
    if check_only and path.exists():      # keep the probe results, redo only the detector check
        res = json.loads(path.read_text())
    else:
        res = None
    Xf, Xv = (None, None) if res else (fused(fit), fused(val))
    res = res or dict(experiment=exp, branches=EXPERIMENTS[exp], dataset=ds, seed=seed, fused_dim=int(Xf.shape[1]),
               note="supplementary analysis, uses labels; not part of A-CIDS")
    models = {"logreg": LogisticRegression(max_iter=1000),
              "gbdt": HistGradientBoostingClassifier(max_iter=200, random_state=seed)}
    for name, mdl in (models.items() if Xf is not None else []):
        t0 = time.time(); mdl.fit(Xf, y[fit]); fit_s = time.time() - t0
        sv = mdl.predict_proba(Xv)[:, 1]
        thr = threshold_macro_f1(y[val], sv)
        st, t0 = [], time.time()
        for i in range(0, len(test), 100_000):
            st.append(mdl.predict_proba(fused(test[i:i + 100_000]))[:, 1])
        st = np.concatenate(st); ms = (time.time() - t0) / len(test) * 1000
        res[f"probe_{name}"] = dict(threshold=thr, test=metrics(y[test], st, thr), fit_seconds=round(fit_s, 1),
                                    inference_ms_per_sample=ms)
        tm = res[f"probe_{name}"]["test"]
        log(f"  sonda {name:6s}: AUC={tm['auc']:.4f} MacroF1={tm['macro_f1']:.4f} FPR={tm['fpr']:.4f} F1={tm['f1']:.4f}")
    # (b) detector check on the UMAP output (standardised with fit statistics)
    m, s = c["Zfit"].mean(0), c["Zfit"].std(0) + 1e-6
    Zn = (c["Zfit"][y[fit] == 0] - m) / s; Zt = (c["Ztest"] - m) / s
    feif = FEIF(seed=seed, **FEIF_ARGS).fit(Zn)
    iso = IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(Zn)
    res["detector_check_umap"] = dict(feif_version=FEIF_VERSION, feif_auc=float(roc_auc_score(y[test], feif.score(Zt, chunk=50_000))),
                                      sklearn_iforest_auc=float(roc_auc_score(y[test], -iso.score_samples(Zt))))
    d = res["detector_check_umap"]
    log(f"  dedektor kontrolu (UMAP): FEIF AUC={d['feif_auc']:.4f}  sklearn IForest AUC={d['sklearn_iforest_auc']:.4f}")
    res["total_seconds"] = round(time.time() - t_start, 1)
    path.write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--dataset", choices=["veremi", "ton"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-done", action="store_true", help="sonucu zaten olan tohumlari atla")
    ap.add_argument("--check-only", action="store_true", help="only redo the FEIF/IForest check")
    a = ap.parse_args()
    from .common import keep_awake; keep_awake()
    log = Logger(RESULTS / "probe_log.txt")
    df = load_table(PROCESSED / a.dataset)
    y = df["label"].to_numpy().astype(int)
    for s in a.seeds:
        if a.skip_done and not a.check_only and (RESULTS / "probes" / f"{a.exp}_{a.dataset}_seed{s}.json").exists():
            log(f"== EK ANALIZ {a.exp} | {a.dataset} | seed {s}: zaten tamam, atlandi"); continue
        log(f"== EK ANALIZ {a.exp} | {a.dataset} | seed {s}")
        run(a.exp, a.dataset, s, df, y, log, a.check_only)


if __name__ == "__main__":
    main()
