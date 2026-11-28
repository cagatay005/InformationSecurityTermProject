"""Experiment runner: branches -> fusion -> UMAP -> VAE -> FEIF -> threshold -> metrics.

  M1 = RoBERTa + TCN (original A-CIDS)   M2 = RoBERTa + TabLLM
  M3 = TCN + TabLLM                       M4 = RoBERTa + TCN + TabLLM
UMAP, VAE and FEIF settings are identical in every experiment; only the branches change.

Protocol per (dataset, seed):
  * train/test = the fixed 80/20 stratified split (splits/<ds>_seed<k>.npz, paper protocol)
  * val = 10% of TRAIN (stratified, same seed) -> early stopping + threshold choice only
  * fit = remaining 90% of train; every learnable step (scalers, TCN, UMAP, VAE, FEIF) uses fit only
  * FEIF is fitted on the NORMAL fit rows only (novelty detection, decision 8 Nov)
  * compute budget: UMAP/VAE/FEIF are fitted on 200k random fit rows; threshold on 50k val rows;
    metrics on the FULL test set.
Fusion / normalisation: each branch is z-scored with statistics of the 200k fit rows and divided
by sqrt(its dimension), so every branch contributes the same total variance, then concatenated.
Usage: python -m src.pipeline --exp M1 --dataset veremi --seeds 0 1 2 3 4 [--smoke]
"""
import argparse, json, time
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, precision_recall_curve)
from sklearn.model_selection import train_test_split

from .common import DATA, EMB, PROCESSED, RESULTS, SPLITS, load_table, write_log
from .feif import FEIF, VERSION as FEIF_VERSION

EXPERIMENTS = {"M1": ["roberta", "tcn"], "M2": ["roberta", "tabllm"],
               "M3": ["tcn", "tabllm"], "M4": ["roberta", "tcn", "tabllm"]}
UMAP_DIM, UMAP_NEIGHBORS, UMAP_MIN_DIST = 64, 15, 0.1
FIT_N, VAL_N = 200_000, 50_000
FEIF_ARGS = dict(n_trees=100, max_depth=10, eps=0.05, psi=256)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); self.f.write(line + "\n"); self.f.flush()


def splits(ds, seed, y):
    s = np.load(SPLITS / f"{ds}_seed{seed}.npz")
    train, test = s["train_idx"], s["test_idx"]
    fit, val = train_test_split(train, test_size=0.10, stratify=y[train], random_state=seed)
    return np.sort(fit), np.sort(val), test


def frozen_branch(name, ds):
    u = np.load(EMB / f"{name}_{ds}_unique.npy", mmap_mode="r")
    idx = np.load(EMB / f"{name}_{ds}_index.npy")
    return lambda rows: np.asarray(u[idx[rows]], dtype=np.float32)


def tcn_branch(ds, seed, df, fit, val, log, smoke):
    from .sequences import group_and_time, step_features
    from .tcn import train_and_embed
    tag = f"tcn_{ds}_seed{seed}" + ("_smoke" if smoke else "")
    path = EMB / f"{tag}.npy"
    if not path.exists():
        log(f"  TCN egitiliyor ({tag}) ...")
        gid, t = group_and_time(df, ds)
        X, names = step_features(df, ds, gid, t)
        emb, info = train_and_embed(X, gid, t, fit, val, seed, log=log,
                                    epochs=2 if smoke else 50, per_epoch=20_000 if smoke else 200_000)
        np.save(path, emb)
        info.update(features=names, n_features=len(names), rows_fit=len(fit))
        (EMB / f"{tag}.json").write_text(json.dumps(info, indent=1))
    else:
        log(f"  TCN onbellekten: {path.name}")
    arr = np.load(path, mmap_mode="r")
    return lambda rows: np.asarray(arr[rows], dtype=np.float32)


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                fpr=fp / max(fp + tn, 1), auc=roc_auc_score(y, score),
                confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))


def threshold_macro_f1(y, s, n=2000):
    cand = np.unique(np.quantile(s, np.linspace(0, 1, n)))
    best, bt = -1.0, float(cand[0])
    for t in cand:
        m = f1_score(y, (s >= t).astype(int), average="macro", zero_division=0)
        if m > best:
            best, bt = m, float(t)
    return bt


def threshold_attack_f1(y, s):
    p, r, th = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(th[np.argmax(f1[:-1])])


def run_one(exp, ds, seed, df, y, smoke, log):
    import umap
    from .vae import fit_select
    t_start = time.time()
    fit_all, val_all, test = splits(ds, seed, y)
    rng = np.random.default_rng(seed)
    n_fit, n_val = (5_000, 2_000) if smoke else (FIT_N, VAL_N)
    fit = np.sort(rng.choice(fit_all, min(n_fit, len(fit_all)), replace=False))
    val = np.sort(rng.choice(val_all, min(n_val, len(val_all)), replace=False))
    if smoke:
        test = np.sort(rng.choice(test, 10_000, replace=False))
    log(f"== {exp} | {ds} | seed {seed} | fit={len(fit):,} val={len(val):,} test={len(test):,}")

    branches = {}
    for b in EXPERIMENTS[exp]:
        if b == "tcn":
            branches[b] = tcn_branch(ds, seed, df, fit_all, val_all, log, smoke)
        else:
            branches[b] = frozen_branch(b, ds)
    stats = {}
    for b, get in branches.items():
        A = get(fit)
        stats[b] = (A.mean(0), A.std(0) + 1e-6, np.sqrt(A.shape[1]))

    def fused(rows):
        parts = []
        for b, get in branches.items():
            m, s, r = stats[b]
            parts.append((get(rows) - m) / s / r)
        return np.concatenate(parts, 1).astype(np.float32)

    Xfit = fused(fit)
    log(f"  birlesik boyut = {Xfit.shape[1]} ({', '.join(f'{b}:{len(stats[b][0])}' for b in branches)})")
    cache = DATA / "cache" / (f"{exp}_{ds}_seed{seed}" + ("_smoke" if smoke else "") + "_umap.npz")
    nan_info = {}
    if cache.exists():
        c = np.load(cache)
        assert np.array_equal(c["fit"], fit) and np.array_equal(c["test"], test), "onbellek satirlari uyusmuyor"
        Zfit, Zval, Ztest, umap_ms = c["Zfit"], c["Zval"], c["Ztest"], float(c["umap_ms"])
        nan_info = json.loads(str(c["nan_info"]))
        log(f"  UMAP onbellekten: {cache.name}")
    else:
        t0 = time.time()
        reducer = umap.UMAP(n_components=UMAP_DIM, n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST,
                            random_state=seed, low_memory=True)
        Zfit = reducer.fit_transform(Xfit)
        log(f"  UMAP fit {time.time() - t0:.0f}s")
        knn = {}

        def umap_tf(rows, name):
            out, t0 = [], time.time()
            for i in range(0, len(rows), 50_000):
                out.append(reducer.transform(fused(rows[i:i + 50_000])))
            Z = np.concatenate(out); ms = (time.time() - t0) / len(rows) * 1000
            # UMAP.transform can return NaN for points whose neighbours are exact duplicates
            # (found 8 Nov on ToN: VAE val loss = nan). Fallback: mean UMAP coordinates of the
            # 15 nearest FIT points in the fused space. Count is logged and reported.
            bad = np.flatnonzero(~np.isfinite(Z).all(1))
            if len(bad):
                if "nn" not in knn:
                    from sklearn.neighbors import NearestNeighbors
                    knn["nn"] = NearestNeighbors(n_neighbors=UMAP_NEIGHBORS).fit(Xfit)
                _, nb = knn["nn"].kneighbors(fused(rows[bad]))
                Z[bad] = Zfit[nb].mean(1)
            nan_info[name] = dict(rows=int(len(bad)), share=float(len(bad) / len(rows)))
            log(f"  UMAP {name}: {len(bad):,} satir NaN -> komsu ortalamasi ({len(bad) / len(rows):.4%})")
            return Z, ms

        Zval, _ = umap_tf(val, "val")
        Ztest, umap_ms = umap_tf(test, "test")
        log(f"  UMAP transform val+test bitti ({umap_ms:.3f} ms/ornek)")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, fit=fit, val=val, test=test, Zfit=Zfit, Zval=Zval, Ztest=Ztest,
                 umap_ms=umap_ms, nan_info=json.dumps(nan_info))
    assert np.isfinite(Zfit).all() and np.isfinite(Zval).all() and np.isfinite(Ztest).all()

    Zall = np.concatenate([Zfit, Zval]); fit_pos = np.arange(len(fit)); val_pos = np.arange(len(fit), len(Zall))
    vae_tf, vae_info = fit_select(Zall, fit_pos, val_pos, seed, log=log, epochs=2 if smoke else 50)
    Ffit, _ = vae_tf(Zfit); Fval, _ = vae_tf(Zval); Ftest, vae_ms = vae_tf(Ztest)
    fm, fs = Ffit.mean(0), Ffit.std(0) + 1e-6
    Ffit, Fval, Ftest = (Ffit - fm) / fs, (Fval - fm) / fs, (Ftest - fm) / fs

    # Decision (8 Nov): FEIF learns NORMAL behaviour only (labels used just to pick normal fit rows).
    # Fitted on all fit rows, the attack-majority ToN data made normal traffic look 'rare' (smoke AUC 0.38).
    normal_fit = Ffit[y[fit] == 0]
    t0 = time.time(); forest = FEIF(seed=seed, **FEIF_ARGS).fit(normal_fit); feif_fit_s = time.time() - t0
    s_val = forest.score(Fval)
    t0 = time.time(); s_test = forest.score(Ftest); feif_ms = (time.time() - t0) / len(test) * 1000
    # Threshold rule (decision 8 Nov): maximise MACRO-F1 on the validation part of TRAIN.
    # Attack-class F1 was used first; on attack-majority data it picks "flag almost everything"
    # (ToN seed 0: FPR 0.85). The attack-F1 threshold is still stored as a secondary result.
    thr, thr_f1 = threshold_macro_f1(y[val], s_val), threshold_attack_f1(y[val], s_val)
    res = dict(experiment=exp, branches=EXPERIMENTS[exp], dataset=ds, seed=seed, smoke=smoke,
               threshold_rule="max macro-F1 on validation", threshold=thr,
               val=metrics(y[val], s_val, thr), test=metrics(y[test], s_test, thr),
               secondary_attack_f1_threshold=dict(threshold=thr_f1, test=metrics(y[test], s_test, thr_f1)),
               n=dict(fit=len(fit), val=len(val), test=len(test), fit_pool=len(fit_all)),
               fused_dim=int(Xfit.shape[1]), vae=vae_info, feif=dict(FEIF_ARGS, version=FEIF_VERSION, fit_seconds=feif_fit_s, trained_on="normal_only", normal_fit_rows=int(len(normal_fit))),
               umap=dict(n_components=UMAP_DIM, n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST, nan_fallback=nan_info),
               inference_ms_per_sample=dict(umap=umap_ms, vae=vae_ms, feif=feif_ms),
               total_seconds=round(time.time() - t_start, 1))
    out = RESULTS / "runs"; out.mkdir(parents=True, exist_ok=True)
    name = f"{exp}_{ds}_seed{seed}" + ("_smoke" if smoke else "")
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    sc = DATA / "scores"; sc.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sc / f"{name}.npz", test_idx=test, score=s_test, y=y[test],
                        val_idx=val, val_score=s_val, y_val=y[val])
    tm = res["test"]
    log(f"  SONUC {name}: F1={tm['f1']:.4f} P={tm['precision']:.4f} R={tm['recall']:.4f} "
        f"FPR={tm['fpr']:.4f} AUC={tm['auc']:.4f} MacroF1={tm['macro_f1']:.4f} ({res['total_seconds']:.0f}s)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--dataset", choices=["veremi", "ton"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="kucuk hizli deneme")
    ap.add_argument("--skip-done", action="store_true", help="sonucu zaten olan tohumlari atla")
    a = ap.parse_args()
    from .common import keep_awake; keep_awake()
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = Logger(RESULTS / "pipeline_log.txt")
    df = load_table(PROCESSED / a.dataset)
    y = df["label"].to_numpy().astype(int)
    for s in a.seeds:
        done = RESULTS / "runs" / (f"{a.exp}_{a.dataset}_seed{s}" + ("_smoke" if a.smoke else "") + ".json")
        if a.skip_done and done.exists():       # resume after an interruption (10 Nov)
            log(f"== {a.exp} | {a.dataset} | seed {s}: zaten tamam, atlandi"); continue
        run_one(a.exp, a.dataset, s, df, y, a.smoke, log)


if __name__ == "__main__":
    main()
