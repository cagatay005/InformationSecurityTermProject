"""Paper threshold rule for FEIF (Frimpong et al., 2025, Alg. 3, step 5): theta = mu_C + 2 sigma_C.

Added 28 Nov after re-checking the paper: Alg. 3 defines the decision threshold as the mean plus
two standard deviations of the anomaly scores. The first version of the pipeline chose the
threshold by maximising Macro-F1 on validation labels; that rule is kept as a secondary result.

Leakage-free reading used here (primary):
  mu_C, sigma_C are computed on the anomaly scores of the VALIDATION rows (part of the training
  split). No labels are used, and the test set is not used for any choice.
Sensitivity check (reported only as such):
  "transductive" = mu_C, sigma_C computed on the test scores themselves (still label-free),
  i.e. the most literal reading of Alg. 3, which scores and thresholds the same set.
  "normal_val" = mu_C, sigma_C of the NORMAL validation rows only (novelty reading, consistent with
  our normal-only FEIF fit; uses validation labels to pick the normal rows).
Bound: by Cantelli's inequality P(C >= mu + 2 sigma) <= 1/5 on the set the statistics come from, so
on data with attack share pi the recall of this rule is at most about 0.2 / pi.
AUC does not depend on the threshold; it is recomputed only as an integrity check against the
run file. Needs only numpy (reads the saved scores, no re-training).
Input : <ACIDS_DATA>/scores/<exp>_<ds>_seed<k>.npz (written by src.pipeline)
Output: results/paper_threshold/<exp>_<ds>_seed<k>.json
Usage : python -m src.paper_threshold
"""
import json
import numpy as np
from .common import DATA, RESULTS

EXPS, DSS, SEEDS = ["M1", "M2", "M3", "M4"], ["ton", "veremi"], [0, 1, 2, 3, 4]
K_SIGMA = 2.0


def auc_rank(y, s):
    """ROC AUC via average ranks (ties handled), numpy only."""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    r = avg[inv]
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec0 = tn / (tn + fn) if tn + fn else 0.0
    rec0 = tn / (tn + fp) if tn + fp else 0.0
    f10 = 2 * prec0 * rec0 / (prec0 + rec0) if prec0 + rec0 else 0.0
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, f1=f1, macro_f1=(f1 + f10) / 2,
                fpr=fp / max(fp + tn, 1), flagged_share=float(p.mean()),
                confusion=dict(tn=tn, fp=fp, fn=fn, tp=tp))


def main():
    out = RESULTS / "paper_threshold"; out.mkdir(parents=True, exist_ok=True)
    for e in EXPS:
        for d in DSS:
            for k in SEEDS:
                name = f"{e}_{d}_seed{k}"
                z = np.load(DATA / "scores" / f"{name}.npz")
                s, y, sv, yv = z["score"], z["y"].astype(int), z["val_score"], z["y_val"].astype(int)
                run = json.loads((RESULTS / "runs" / f"{name}.json").read_text())
                assert len(s) == run["n"]["test"] and len(sv) == run["n"]["val"], name
                auc = auc_rank(y, s)
                assert abs(auc - run["test"]["auc"]) < 1e-6, (name, auc, run["test"]["auc"])
                thr = float(sv.mean() + K_SIGMA * sv.std())
                thr_t = float(s.mean() + K_SIGMA * s.std())
                svn = sv[yv == 0]; thr_n = float(svn.mean() + K_SIGMA * svn.std())
                tm = metrics(y, s, thr); tm["auc"] = auc
                tt = metrics(y, s, thr_t); tt["auc"] = auc
                tn_ = metrics(y, s, thr_n); tn_["auc"] = auc
                res = dict(experiment=e, dataset=d, seed=k,
                           rule="theta = mean + 2*std of validation anomaly scores (Alg. 3 of the paper; no labels)",
                           threshold=thr, score_stats_val=dict(mean=float(sv.mean()), std=float(sv.std())),
                           val=metrics(yv, sv, thr), test=tm,
                           sensitivity_transductive=dict(rule="theta = mean + 2*std of the test scores (no labels)",
                                                         threshold=thr_t, test=tt),
                           sensitivity_normal_val=dict(rule="theta = mean + 2*std of NORMAL validation scores (uses val labels)",
                                                       threshold=thr_n, test=tn_),
                           macro_f1_rule_for_reference=dict(threshold=run["threshold"], test=run["test"]))
                (out / f"{name}.json").write_text(json.dumps(res, indent=1))
                print(f"{name}: thr={thr:.4f} flagged={tm['flagged_share']:.3f} P={tm['precision']:.3f} "
                      f"R={tm['recall']:.3f} MF1={tm['macro_f1']:.3f} FPR={tm['fpr']:.3f} | trans R={tt['recall']:.3f} "
                      f"FPR={tt['fpr']:.3f} | normal R={tn_['recall']:.3f} FPR={tn_['fpr']:.3f} MF1={tn_['macro_f1']:.3f} | macroF1-rule MF1={run['test']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
