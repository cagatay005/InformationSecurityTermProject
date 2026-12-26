"""Supplementary analysis (26 Dec) -- NOT part of A-CIDS: is the signal lost in FEIF or before it?

For every (experiment, dataset, seed), on the stored UMAP output of the pipeline run, three detectors are
fitted on the same NORMAL fit rows: our FEIF, scikit-learn IsolationForest, and the mean distance to the
5 nearest normal rows (kNN). All use the same threshold rule, mu + 2 sigma of the scores of the NORMAL
validation rows (validation labels only pick those rows). Evaluated on a fixed 50k-row test sample, once on
all rows and once without test rows whose model inputs also occur in the training split (exact duplicates).
Nothing here is used to choose any setting of the A-CIDS pipeline.
Usage: python -m src.knn_check            (all runs; finished runs are skipped)
"""
import json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

from .common import DATA, PROCESSED, RESULTS, keep_awake, load_table
from .feif import FEIF
from .paper_threshold import auc_rank, metrics
from .sequences import TON_LOG, TON_PORTS, VEREMI_NUM
from .texts import TON_TEXT_FIELDS

N_TEST = 50_000


def input_hash(df, ds):
    """Hash of all model-input fields of a record (no identifiers, no times, no label)."""
    cols = VEREMI_NUM if ds == "veremi" else TON_TEXT_FIELDS + TON_LOG + TON_PORTS
    h = np.zeros(len(df), dtype=np.uint64)
    for c in cols:
        v = df[c] if ds == "veremi" else df[c].astype(str)
        h = h * np.uint64(1000003) + pd.util.hash_pandas_object(v, index=False).to_numpy()
    return h


def run(exp, ds, seed, y, h):
    t0 = time.time()
    c = np.load(DATA / "cache" / f"{exp}_{ds}_seed{seed}_umap.npz")
    fit, val, test = c["fit"], c["val"], c["test"]
    Zf, Zt = c["Zfit"], c["Ztest"]
    m, s = Zf.mean(0), Zf.std(0) + 1e-6
    p = np.sort(np.random.default_rng(0).choice(len(test), N_TEST, replace=False))
    N, V, T = (Zf[y[fit] == 0] - m) / s, (c["Zval"][y[val] == 0] - m) / s, (Zt[p] - m) / s
    rows = test[p]; yt = y[rows]
    train = np.ones(len(y), bool); train[test] = False
    new = ~np.isin(h[rows], np.unique(h[train]))
    feif = FEIF(n_trees=100, max_depth=10, eps=0.05, psi=256, seed=seed).fit(N)
    iso = IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(N)
    nn = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(N)
    dist = lambda X: np.concatenate([np.log(nn.kneighbors(X[i:i + 5000])[0].mean(1) + 1e-6) for i in range(0, len(X), 5000)])
    res = dict(experiment=exp, dataset=ds, seed=seed, n_normal_fit=len(N), n_test=N_TEST,
               test_duplicate_share=float(1 - new.mean()), note="supplementary analysis; not part of A-CIDS")
    for name, f in (("feif", feif.score), ("iforest", lambda X: -iso.score_samples(X)), ("knn", dist)):
        sv, st = f(V), f(T); thr = float(sv.mean() + 2 * sv.std())
        for tag, k in (("", np.ones(len(yt), bool)), ("_no_duplicates", new)):
            r = metrics(yt[k], st[k], thr)
            res[name + tag] = dict(auc=float(auc_rank(yt[k], st[k])), recall=float(r["recall"]), fpr=float(r["fpr"]),
                                   macro_f1=float(r["macro_f1"]), n=int(k.sum()), n_attack=int(yt[k].sum()))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    keep_awake()
    out = RESULTS / "knn_check"; out.mkdir(parents=True, exist_ok=True)
    for ds in ("ton", "veremi"):
        df = load_table(PROCESSED / ds); y = df["label"].to_numpy().astype(int); h = input_hash(df, ds)
        print(ds, "exact duplicate share of all rows:", round(1 - len(np.unique(h)) / len(h), 4), flush=True)
        del df
        for seed in range(5):
            for exp in ("M1", "M4", "M2", "M3"):
                path = out / f"{exp}_{ds}_seed{seed}.json"
                if path.exists():
                    continue
                r = run(exp, ds, seed, y, h); path.write_text(json.dumps(r, indent=1))
                print(exp, ds, seed, {k: round(r[k]["auc"], 3) for k in ("feif", "iforest", "knn", "knn_no_duplicates")},
                      f"dup={r['test_duplicate_share']:.3f} {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
