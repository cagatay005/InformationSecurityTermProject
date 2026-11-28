"""Aggregate all experiments into the paper's tables and figures (12 Nov).

Input : results/all_results_bundle.json (runs, probes, diagnostics, embedding logs; built from
        results/runs, results/probes and results/*.json)
Output: results/analysis/tables/*.csv|.md and results/analysis/figures/*.png
Statistics: paired over the 5 seeds (same seed = same split for every experiment):
  paired t-test and Wilcoxon signed-rank (n = 5 -> smallest possible two-sided Wilcoxon p = 0.0625).
Thresholds (28 Nov): the PRIMARY decision rule is the paper's theta = mean + 2 std of the anomaly
  scores (Alg. 3; computed on validation scores without labels, see src.paper_threshold). The earlier
  label-tuned rule (max Macro-F1 on validation) is reported as a secondary result ("tuned").
  AUC does not depend on the threshold.
Usage: python -m src.analyze [bundle.json] [out_dir]
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPS = ["M1", "M2", "M3", "M4"]
NAMES = {"M1": "M1 RoBERTa+TCN", "M2": "M2 RoBERTa+TabLLM", "M3": "M3 TCN+TabLLM", "M4": "M4 RoBERTa+TCN+TabLLM"}
DS = {"ton": "ToN-IoT", "veremi": "VeReMi"}
METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr", "auc"]
SEEDS = range(5)
# Frimpong et al. (2025): Table 2 (FEIF, %) and Table 7 (FPR, latency)
PAPER = {"veremi": dict(accuracy=.9912, precision=.9905, recall=.9892, f1=.9902, auc=.9911),
         "ton": dict(accuracy=.9927, precision=.9918, recall=.9904, f1=.9912, auc=.9925)}
PAPER_FPR, PAPER_LATENCY_MS = 0.02, 150.0
# own colour theme (12 Nov): navy, teal, sand, coral
NAVY, TEAL, SAND, CORAL = "#1F3A5F", "#2A9D8F", "#E9C46A", "#E76F51"
NAVY_L, CORAL_L = "#D6E0EC", "#FADBD2"
EDGE = dict(edgecolor=NAVY, linewidth=0.6)


def ms(v, d=3):
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def main():
    bundle = Path(sys.argv[1] if len(sys.argv) > 1 else "results/all_results_bundle.json")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/analysis")
    T, F = out / "tables", out / "figures"; T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    B = json.loads(bundle.read_text())
    run = lambda e, d, s: B["runs"][f"{e}_{d}_seed{s}.json"]
    prb = lambda e, d, s: B["probes"][f"{e}_{d}_seed{s}.json"]
    pth = lambda e, d, s: B["paper_threshold"][f"{e}_{d}_seed{s}.json"]
    RULE = {"paper": lambda e, d, s: pth(e, d, s)["test"], "tuned": lambda e, d, s: run(e, d, s)["test"]}
    flagged = lambda r: (r["confusion"]["fp"] + r["confusion"]["tp"]) / sum(r["confusion"].values())

    # ---- 1. main results (A-CIDS pipeline, test set), primary = paper rule, secondary = tuned ----
    rows, long = [], []
    for rule, get in RULE.items():
        for d in DS:
            for e in EXPS:
                vals = {m: [get(e, d, s)[m] for s in SEEDS] for m in METRICS}
                vals["flagged_share"] = [flagged(get(e, d, s)) for s in SEEDS]
                rows.append(dict(rule=rule, dataset=DS[d], experiment=NAMES[e],
                                 **{m: ms(v) for m, v in vals.items()}))
                for s in SEEDS:
                    long.append(dict(rule=rule, dataset=d, experiment=e, seed=s, **{m: v[s] for m, v in vals.items()}))
    all_df = pd.DataFrame(rows); long_all = pd.DataFrame(long)
    all_df[all_df.rule == "paper"].drop(columns="rule").to_csv(T / "main_results.csv", index=False)
    all_df[all_df.rule == "tuned"].drop(columns="rule").to_csv(T / "main_results_tuned_threshold.csv", index=False)
    long_all.to_csv(T / "per_seed_results.csv", index=False)
    long_df = long_all[long_all.rule == "paper"]; long_tuned = long_all[long_all.rule == "tuned"]

    # ---- 1b. threshold sensitivity (mean over the 5 seeds) ----
    sens = []
    for d in DS:
        for e in EXPS:
            g = [pth(e, d, s) for s in SEEDS]
            variants = {"paper rule, validation scores (primary)": [x["test"] for x in g],
                        "paper rule, test scores (transductive)": [x["sensitivity_transductive"]["test"] for x in g],
                        "paper rule, normal validation scores": [x["sensitivity_normal_val"]["test"] for x in g],
                        "tuned: max Macro-F1 (validation labels)": [run(e, d, s)["test"] for s in SEEDS]}
            for v, L in variants.items():
                sens.append(dict(dataset=DS[d], experiment=e, threshold_rule=v,
                                 flagged_share=round(np.mean([flagged(x) for x in L]), 3),
                                 **{m: round(np.mean([x[m] for x in L]), 3) for m in ["precision", "recall", "macro_f1", "fpr"]}))
    pd.DataFrame(sens).to_csv(T / "threshold_sensitivity.csv", index=False)

    # ---- 2. three-level comparison: paper vs our M1 vs M2-M4 (both threshold rules) ----
    cmp = []
    for d in DS:
        p = PAPER[d]
        cmp.append(dict(dataset=DS[d], source="Paper (Table 2, FEIF)", **{m: f"{p[m]:.4f}" for m in p}, fpr=f"{PAPER_FPR:.2f} (Table 7)", macro_f1="n/r"))
        for rule, L in [("paper rule", long_df), ("tuned threshold", long_tuned)]:
            for e in EXPS:
                g = L[(L.dataset == d) & (L.experiment == e)]
                cmp.append(dict(dataset=DS[d], source=f"Ours {NAMES[e]} ({rule})", **{m: f"{g[m].mean():.4f}" for m in METRICS}))
    pd.DataFrame(cmp).to_csv(T / "three_level_comparison.csv", index=False)

    # ---- 3. paired statistics vs M1 ----
    st = []
    TESTS = [("auc", "paper", "auc"), ("macro_f1", "paper", "macro_f1"), ("recall", "paper", "recall"),
             ("fpr", "paper", "fpr"), ("macro_f1_tuned", "tuned", "macro_f1"), ("fpr_tuned", "tuned", "fpr")]
    for d in DS:
        for lab, rule, m in TESTS:
            base = np.array([RULE[rule]("M1", d, s)[m] for s in SEEDS])
            for e in ["M2", "M3", "M4"]:
                x = np.array([RULE[rule](e, d, s)[m] for s in SEEDS]); diff = x - base
                t = stats.ttest_rel(x, base)
                w = stats.wilcoxon(x, base) if np.any(diff != 0) else None
                st.append(dict(dataset=DS[d], metric=lab, comparison=f"{e} - M1", mean_diff=round(diff.mean(), 4),
                               sd_diff=round(diff.std(ddof=1), 4), wins=int((diff > 0).sum()),
                               t=round(float(t.statistic), 3), p_ttest=round(float(t.pvalue), 4),
                               p_wilcoxon=round(float(w.pvalue), 4) if w else None))
    pd.DataFrame(st).to_csv(T / "paired_tests_vs_M1.csv", index=False)

    # ---- 4. supplementary probe + detector check ----
    pr = []
    for d in DS:
        for e in EXPS:
            g = [prb(e, d, s) for s in SEEDS]
            pr.append(dict(dataset=DS[d], experiment=NAMES[e],
                           pipeline_auc=ms([run(e, d, s)["test"]["auc"] for s in SEEDS]),
                           probe_logreg_auc=ms([x["probe_logreg"]["test"]["auc"] for x in g]),
                           probe_gbdt_auc=ms([x["probe_gbdt"]["test"]["auc"] for x in g]),
                           probe_gbdt_macro_f1=ms([x["probe_gbdt"]["test"]["macro_f1"] for x in g]),
                           probe_gbdt_fpr=ms([x["probe_gbdt"]["test"]["fpr"] for x in g], 4),
                           feif_on_umap_auc=ms([x["detector_check_umap"]["feif_auc"] for x in g]),
                           iforest_on_umap_auc=ms([x["detector_check_umap"]["sklearn_iforest_auc"] for x in g])))
    pd.DataFrame(pr).to_csv(T / "supplementary_probe.csv", index=False)

    # ---- 5. diagnostics (stage ablation, seed 0, validation rows) ----
    dg = []
    for d in DS:
        D = B["other"][f"diagnose_{d}_seed0.json"]
        for stg in ["raw", "roberta", "tcn", "fused", "umap"]:
            dg.append(dict(dataset=DS[d], stage=stg, dim=D[stg]["dim"], feif_auc=round(D[stg]["feif_auc"], 3),
                           probe_logreg_auc=round(D[stg]["probe_logreg_auc"], 3), probe_gbdt_auc=round(D[stg]["probe_gbdt_auc"], 3)))
        dg.append(dict(dataset=DS[d], stage="full M1 (UMAP+VAE+FEIF)", dim=16, feif_auc=round(D["full_pipeline_val_auc"], 3)))
    pd.DataFrame(dg).to_csv(T / "diagnostic_stage_ablation.csv", index=False)

    # ---- 6. inference cost (ms per sample) ----
    inf = []
    for d in DS:
        rob, tab = B["other"][f"embed_roberta_{d}.json"], B["other"][f"embed_tabllm_{d}.json"]
        br = {"roberta": rob["seconds"] / rob["unique_texts"] * 1000, "tabllm": tab["seconds"] / tab["unique_texts"] * 1000,
              "tcn": np.median([B["other"][f"tcn_{d}_seed{s}.json"]["inference_ms_per_sample"] for s in SEEDS])}
        for e in EXPS:
            parts = {k: np.median([run(e, d, s)["inference_ms_per_sample"][k] for s in SEEDS]) for k in ["umap", "vae", "feif"]}
            brs = {b: br[b] for b in run(e, d, 0)["branches"]}
            inf.append(dict(dataset=DS[d], experiment=NAMES[e], **{f"{b}_ms": round(v, 4) for b, v in brs.items()},
                            umap_ms=round(parts["umap"], 4), vae_ms=round(parts["vae"], 4), feif_ms=round(parts["feif"], 4),
                            total_ms=round(sum(brs.values()) + sum(parts.values()), 3)))
    pd.DataFrame(inf).to_csv(T / "inference_time_ms.csv", index=False)

    # ---- 7. confusion matrices (summed over 5 seeds) ----
    cm = []
    for rule, get in RULE.items():
        for d in DS:
            for e in EXPS:
                c = {k: sum(get(e, d, s)["confusion"][k] for s in SEEDS) for k in ["tn", "fp", "fn", "tp"]}
                cm.append(dict(rule=rule, dataset=DS[d], experiment=e, **c))
    cm_df = pd.DataFrame(cm); cm_df.to_csv(T / "confusion_matrices_sum5seeds.csv", index=False)

    for name in ["main_results", "main_results_tuned_threshold", "threshold_sensitivity", "three_level_comparison",
                 "paired_tests_vs_M1", "supplementary_probe",
                 "diagnostic_stage_ablation", "inference_time_ms", "confusion_matrices_sum5seeds"]:
        (T / f"{name}.md").write_text(pd.read_csv(T / f"{name}.csv").to_markdown(index=False))

    # ================= figures =================
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # Fig A: AUC and Macro-F1 per experiment (mean ± sd), pipeline vs probe AUC
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), sharey=True)
    sel = lambda L, d, e: L[(L.dataset == d) & (L.experiment == e)]
    for ax, d in zip(axes, DS):
        x = np.arange(4); w = 0.2
        auc = [sel(long_df, d, e)["auc"] for e in EXPS]
        mf1 = [sel(long_df, d, e)["macro_f1"] for e in EXPS]
        mf1t = [sel(long_tuned, d, e)["macro_f1"] for e in EXPS]
        pg = [[prb(e, d, s)["probe_gbdt"]["test"]["auc"] for s in SEEDS] for e in EXPS]
        ax.bar(x - 1.5 * w, [a.mean() for a in auc], w, yerr=[a.std(ddof=1) for a in auc], color=NAVY, ecolor=CORAL, capsize=2, label="A-CIDS AUC", **EDGE)
        ax.bar(x - 0.5 * w, [a.mean() for a in mf1], w, yerr=[a.std(ddof=1) for a in mf1], color=TEAL, ecolor=CORAL, capsize=2, label=r"Macro-F1, paper rule $\mu+2\sigma$", **EDGE)
        ax.bar(x + 0.5 * w, [a.mean() for a in mf1t], w, yerr=[a.std(ddof=1) for a in mf1t], color=NAVY_L, ecolor=CORAL, capsize=2, label="Macro-F1, tuned threshold", **EDGE)
        ax.bar(x + 1.5 * w, [np.mean(a) for a in pg], w, color=SAND, hatch="///", label="Supervised probe AUC (suppl.)", **EDGE)
        ax.axhline(PAPER[d]["auc"], color=CORAL, ls="--", lw=1.2, label="Paper AUC (Table 2)")
        ax.axhline(0.5, color="#555", ls=":", lw=0.8)
        ax.set_xticks(x, EXPS); ax.set_title(DS[d]); ax.set_ylim(0.0, 1.05)
    axes[0].set_ylabel("score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(F / "fig_results.png", dpi=300); plt.close(fig)

    # Fig B: stage ablation (FEIF vs probe)
    dgf = pd.read_csv(T / "diagnostic_stage_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
    for ax, d in zip(axes, DS):
        g = dgf[(dgf.dataset == DS[d]) & dgf.probe_gbdt_auc.notna()]
        x = np.arange(len(g))
        ax.plot(x, g.probe_gbdt_auc, "o-", color=NAVY, mfc=SAND, mec=NAVY, ms=6, label="Supervised probe (GBDT)")
        ax.plot(x, g.feif_auc, "s-", color=CORAL, mfc=CORAL_L, mec=CORAL, ms=6, label="FEIF (unsupervised)")
        ax.axhline(0.5, color="#999", ls=":", lw=0.8)
        ax.set_xticks(x, ["raw", "RoB.", "TCN", "fused", "UMAP"], fontsize=6.5, rotation=0); ax.set_title(DS[d], fontsize=8)
        ax.set_ylim(0.4, 1.06); ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("AUC (validation)", fontsize=7)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(F / "fig_stage_ablation.png", dpi=300); plt.close(fig)

    # Fig C: confusion matrices of M1 (row-normalised, 5 seeds summed): paper rule vs tuned threshold
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.35))
    for ax, (d, rule) in zip(axes, [(d, r) for d in DS for r in ["paper", "tuned"]]):
        e = "M1"
        c = cm_df[(cm_df.rule == rule) & (cm_df.dataset == DS[d]) & (cm_df.experiment == e)].iloc[0]
        M = np.array([[c.tn, c.fp], [c.fn, c.tp]], float); Mn = M / M.sum(1, keepdims=True)
        from matplotlib.colors import LinearSegmentedColormap
        ax.imshow(Mn, cmap=LinearSegmentedColormap.from_list("p", ["#ffffff", TEAL, NAVY]), vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{Mn[i, j]:.2f}", ha="center", va="center", color="white" if Mn[i, j] > .5 else "black", fontsize=6.5)
        ax.set_xticks([0, 1], ["N", "A"], fontsize=6); ax.set_yticks([0, 1], ["N", "A"], fontsize=6)
        ax.set_title(f"{DS[d].replace('-IoT','')} " + (r"$\mu+2\sigma$" if rule == "paper" else "tuned"), fontsize=6.5)
        ax.set_xlabel("pred.", fontsize=6)
    axes[0].set_ylabel("true", fontsize=6)
    fig.tight_layout(); fig.savefig(F / "fig_confusion.png", dpi=300); plt.close(fig)
    print("analysis written to", out)


if __name__ == "__main__":
    main()
