"""Savunma demosu: M1 pipeline'inin son asamalarini gercek test kayitlari uzerinde canli calistirir.

Kullanilan kod projenin kendi modulleridir (src.vae, src.feif, src.paper_threshold).
RoBERTa + TCN + UMAP ciktisi C:/acids_data/cache icinden okunur (UMAP tek basina ~20 dk surer).
VAE ilk calistirmada egitilir ve ciktisi saklanir; FEIF her seferinde canli egitilir.
kNN ve GBDT yalnizca TESHIS icindir, A-CIDS'in parcasi degildir.
Kullanim: python -m src.demo --dataset ton|veremi      python -m src.demo --tables | --smoke
"""
import argparse, json, sys, time
import numpy as np

from .common import DATA, PROCESSED, RESULTS
from .feif import FEIF
from .paper_threshold import auc_rank, metrics

SEED, N_VAL, N_TEST = 0, 50_000, 20_000
NAMES = {"ton": "ToN-IoT", "veremi": "VeReMi Extension"}


def baslik(s):
    print("\n" + "=" * 78 + f"\n {s}\n" + "=" * 78, flush=True)


def features(ds):
    """UMAP onbellegi -> VAE (32 boyut, en onemli 16) -> standartlastirma. Sonuc saklanir."""
    path = DATA / "demo" / f"M1_{ds}_seed{SEED}_features.npz"
    if path.exists():
        z = np.load(path)
        print(f"  VAE ciktisi kayitli: {path}")
        return {k: z[k] for k in z.files}
    import pandas as pd, torch
    from .vae import fit_select
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Ilk calistirma: VAE egitiliyor ({dev}), birkac dakika surer. Sonraki acilislarda atlanir.")
    y = pd.read_parquet(PROCESSED / f"{ds}.parquet", columns=["label"])["label"].to_numpy().astype(int)
    c = np.load(DATA / "cache" / f"M1_{ds}_seed{SEED}_umap.npz")
    Zf, Zv, Zt, fit, val, test = (c[k] for k in ("Zfit", "Zval", "Ztest", "fit", "val", "test"))
    n = len(Zf)
    tf, _ = fit_select(np.concatenate([Zf, Zv]), np.arange(n), np.arange(n, n + len(Zv)), SEED, device=dev)
    Ff, Fv = tf(Zf)[0], tf(Zv)[0]
    m, s = Ff.mean(0), Ff.std(0) + 1e-6
    p = np.sort(np.random.default_rng(0).choice(len(Zt), N_TEST, replace=False))
    Ft = tf(Zt[p])[0]
    r = dict(Ff=(Ff - m) / s, Fv=(Fv - m) / s, Ft=(Ft - m) / s,
             yf=y[fit], yv=y[val], yt=y[test[p]], rows=test[p])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **r)
    return r


def satir(ad, m, auc):
    print(f"  {ad:<34} AUC {auc:.3f} | yakalanan saldiri %{100 * m['recall']:5.1f} | yanlis alarm %{100 * m['fpr']:5.1f}")


def ham_alanlar(ds, rows):
    import pyarrow.parquet as pq
    cols = (["proto", "service", "conn_state", "duration", "src_bytes", "dst_bytes", "type"] if ds == "ton" else
            ["attack_file", "pos_x", "pos_y", "spd_x", "spd_y"])
    f = PROCESSED / f"{ds}.parquet"
    have = pq.read_schema(f).names
    return pq.read_table(f, columns=[c for c in cols if c in have]).take(rows).to_pandas()


def calistir(ds):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neighbors import NearestNeighbors
    t0 = time.time()
    baslik(f"1) VERI VE OZELLIKLER  -  {NAMES[ds]}, M1 (RoBERTa + TCN), seed {SEED}")
    print("  RoBERTa 768 + TCN 64 = 832  ->  UMAP 64  ->  VAE 32, en onemli 16  ->  FEIF")
    d = features(ds)
    Ff, Fv, Ft, yf, yv, yt = (d[k] for k in ("Ff", "Fv", "Ft", "yf", "yv", "yt"))
    normal = Ff[yf == 0]
    print(f"  egitim {len(Ff):,} (normal {len(normal):,}) | validation {len(Fv):,} | test ornegi {len(Ft):,}"
          f" (saldiri %{100 * yt.mean():.1f})")

    baslik("2) FEIF CANLI EGITIM (100 agac, derinlik 10, eps 0.05, yalniz normal trafik)")
    t = time.time(); forest = FEIF(n_trees=100, max_depth=10, eps=0.05, psi=256, seed=SEED).fit(normal)
    print(f"  egitim {time.time() - t:.1f} sn | en derin agac {int(max(x.depth.max() for x in forest.trees))}")
    t = time.time(); sv, st = forest.score(Fv), forest.score(Ft)
    print(f"  {len(Fv) + len(Ft):,} kayit skorlandi, {time.time() - t:.1f} sn")

    baslik("3) MAKALENIN ESIGI: teta = mu + 2 sigma (Alg. 3, adim 5)")
    thr = float(sv.mean() + 2 * sv.std()); m = metrics(yt, st, thr)
    print(f"  mu={sv.mean():.4f}  sigma={sv.std():.4f}  teta={thr:.4f}")
    satir("FEIF (canli)", m, auc_rank(yt, st))
    k = json.loads((RESULTS / "paper_threshold" / f"M1_{ds}_seed{SEED}.json").read_text())["test"]
    satir("Kayitli kosu (tam test seti)", k, k["auc"])
    pay = yt.mean()
    print(f"  Cantelli: bu kural en fazla %20 kayit isaretler -> saldiri payi %{100 * pay:.0f} iken "
          f"recall tavani ~%{100 * min(1, .2 / pay):.0f}, skorlar kusursuz olsa bile.")

    baslik("4) NEDEN YAKALAYAMIYOR?  (teshis, A-CIDS'in parcasi degil)")
    a = FEIF(n_trees=100, max_depth=10, eps=0.05, psi=256, seed=SEED).fit(Ff)
    print(f"  a) FEIF tum satirlarla egitilseydi     AUC {auc_rank(yt, a.score(Ft)):.3f}"
          "   (0.5'in alti = skor yonu ters)")
    nn = NearestNeighbors(n_neighbors=5).fit(normal)
    kd = lambda X: np.log(nn.kneighbors(X)[0].mean(1) + 1e-6)
    kv, kt = kd(Fv), kd(Ft); kn = kv[yv == 0]; kthr = float(kn.mean() + 2 * kn.std())
    sn = sv[yv == 0]; nthr = float(sn.mean() + 2 * sn.std())
    print("  b) Ayni 16 ozellik, ayni normal trafik, ayni esik kurali (normal validation mu+2s):")
    satir("   FEIF (asagidakiyle ayni esik)", metrics(yt, st, nthr), auc_rank(yt, st))
    satir("   kNN (normale uzaklik)", metrics(yt, kt, kthr), auc_rank(yt, kt))
    g = HistGradientBoostingClassifier(random_state=0).fit(Ff, yf).predict_proba(Ft)[:, 1]
    satir("   GBDT (etiketli)", metrics(yt, g, .5), auc_rank(yt, g))
    print("  Aradaki fark, bilginin ozelliklerde kaldigini ve FEIF adiminda kaybedildigini gosterir.")

    baslik("5) ORNEK KAYITLAR (test setinden rastgele, secilmemis)")
    r = np.random.default_rng()
    i = np.concatenate([r.choice(np.flatnonzero(yt == c), 4, replace=False) for c in (0, 1)])
    ham = ham_alanlar(ds, d["rows"][i])
    ad = lambda b: "SALDIRI" if b else "normal"
    for j, q in enumerate(i):
        print(f"\n  [{j + 1}] " + "  ".join(f"{c}={v}" for c, v in ham.iloc[j].items()))
        print(f"      FEIF skor {st[q]:.4f} (teta {thr:.4f}) -> {ad(st[q] >= thr):8s}"
              f"kNN -> {ad(kt[q] >= kthr):8s}GERCEK: {ad(yt[q])}")
    print(f"\n  Toplam sure {time.time() - t0:.0f} sn")


def tablolar():
    for f, b in (("three_level_comparison.md", "Uc duzeyli karsilastirma: makale / bizim M1 / M2-M4"),
                 ("main_results.md", "Makalenin esigi (5 seed)"),
                 ("inference_time_ms.md", "Kayit basina inference time (ms)"),
                 ("confusion_matrices_sum5seeds.md", "Karisiklik matrisleri (5 seed toplami)"),
                 ("main_results_tuned_threshold.md", "Etiketle ayarlanmis esik (yalniz referans)"),
                 ("supplementary_probe.md", "Ek analiz: ayni ozelliklerde denetimli siniflandirici")):
        baslik(b); print((RESULTS / "analysis" / "tables" / f).read_text(encoding="utf-8"))


def smoke():
    """Tum zincir kucuk orneklerle: TCN (kayitli) -> UMAP -> VAE -> FEIF. Asil sonuclara dokunmaz."""
    from . import pipeline
    baslik("UCTAN UCA KUCUK DENEME (5.000 egitim satiri, 2 epoch; sayilar anlamli degildir)")
    (DATA / "cache" / "M1_ton_seed0_smoke_umap.npz").unlink(missing_ok=True)
    pipeline.RESULTS = DATA / "demo" / "smoke_sonuc"
    sys.argv = ["pipeline", "--exp", "M1", "--dataset", "ton", "--seeds", "0", "--smoke"]
    pipeline.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ton", "veremi"], default="ton")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    try:
        tablolar() if a.tables else smoke() if a.smoke else calistir(a.dataset)
    except FileNotFoundError as e:
        sys.exit(f"\nEKSIK DOSYA: {e}\nC:\\acids_data klasoru bu bilgisayarda olmali.")
