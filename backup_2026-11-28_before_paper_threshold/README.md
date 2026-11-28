# A-CIDS reproduction + TabLLM branch (M1–M4)

Term project, Karadeniz Technical University, Computer Engineering.
Authors: Mustafa Çağatay ÖZDEM (434371), Mehmet Akif EROĞLU (434383), Muhammet Emin FİDAN (439516).

The code reproduces A-CIDS (Frimpong et al., *Eng. Appl. Artif. Intell.* 158, 111563, 2025):
RoBERTa + TCN → UMAP → VAE → FEIF. It adds a TabLLM branch, which takes a FLAN-T5 intermediate-layer embedding of the serialised row. It then runs the four required experiments on VeReMi Extension and ToN-IoT, all on the same train/validation/test splits.

| Experiment | Branches | Fused dimension |
|---|---|---|
| M1 (baseline) | RoBERTa + TCN | 832 |
| M2 | RoBERTa + TabLLM | 1536 |
| M3 | TCN + TabLLM | 832 |
| M4 (proposed) | RoBERTa + TCN + TabLLM | 1600 |

UMAP, VAE and FEIF settings are identical in all four experiments.

## 1. Requirements

- Windows 10/11 with an NVIDIA GPU (≥ 6 GB; we used an RTX 4050 Laptop), 16 GB RAM, about 60 GB of free disk space.
- Python 3.11. `setup_env.bat` creates the virtual environment at `C:\acids_data\venv` and installs PyTorch (CUDA 12.6) and `requirements.txt`.
- Versions used: Python 3.11.9, PyTorch 2.14.1+cu126, transformers 5.22.2, umap-learn 0.5.12, scikit-learn 1.9.1, numpy 2.0.2, pandas 3.1.1.
- Large data lives outside the project, in `C:\acids_data` (see `configs/paths.yaml`). To use another location, set the environment variable `ACIDS_DATA`.

## 2. Data (manual download)

1. **VeReMi Extension.** `scripts\veremi_indir.bat` downloads the 19 `<Attack>_0709.zip` files (12.6 GB, resumable) from Zenodo into `C:\acids_data\raw\veremi_ext_0709`. `python scripts\veremi_inventory.py` then checks the CRCs.
2. **ToN-IoT, "Processed Network dataset".** Download the 23 files `Network_dataset_1.csv` … `Network_dataset_23.csv` from the official UNSW ToN-IoT page. Put them in `C:\acids_data\raw\ton_iot\Processed_Network_dataset\Processed_Network_dataset\`.

## 3. Running

`run_all.bat` runs the whole study from scratch. On an RTX 4050 this takes about 2–3 days of computation. Every step can be resumed: finished experiment seeds are skipped (`--skip-done`).

| Step | Command | Output | Time |
|---|---|---|---|
| Data preparation | `python -m src.prepare_veremi`, `python -m src.prepare_ton` | `processed/*.parquet` | 1 h |
| Fixed 80/20 stratified splits, seeds 0–4 | `python -m src.make_splits` | `splits/<ds>_seed<k>.npz` | min |
| RoBERTa embeddings (frozen) | `python -m src.embed_roberta ton\|veremi` | `embeddings/roberta_*` | 1 h |
| TabLLM embeddings (frozen FLAN-T5, layer 6) | `python scripts\download_tabllm_model.py`, then `python -m src.embed_tabllm ton\|veremi` | `embeddings/tabllm_*` | 6.5 h |
| A-CIDS pipeline (TCN is trained inside) | `python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4` | `results/runs/*.json` | ~25 min per run |
| Supplementary probe and detector check | `python -m src.probe --exp M1 --dataset ton` | `results/probes/*.json` | ~8 min per run |
| Stage-wise diagnostics | `python -m src.diagnose` | `results/diagnose_*.json` | 30 min |
| Tables and figures | `python -m src.bundle`, `python -m src.analyze`, `python -m src.figure_architecture` | `results/analysis/` | min |

A quick functional test is `python -m src.pipeline --exp M1 --dataset ton --seeds 0 --smoke`. It uses small samples and runs 2 epochs.

## 4. Protocol and leakage controls

- **Train/test split.** 80/20 stratified, as in the paper, with 5 seeds (0–4). The split files are saved once and used by M1–M4.
- **Validation.** 10 % of each training split (stratified) is used only for early stopping and for the decision threshold (maximum Macro-F1). The paper describes no validation set, so this is our choice.
- **Fitting.** Scalers, TCN, UMAP, VAE and FEIF are fitted on training rows only. UMAP, VAE and FEIF use a sample of 200k rows. FEIF is fitted on the normal training rows. The test set is never used for any choice.
- **Excluded inputs.** Identifiers, IP addresses, time stamps and labels are never inputs. RoBERTa and FLAN-T5 are frozen. The TCN is self-supervised (next-step prediction).
- **Supervised probe.** `src/probe.py` and `src/diagnose.py` use labels. They are a diagnostic, reported separately, and are not part of A-CIDS. `diagnose.py` evaluates on validation rows only.

All decisions, deviations from the paper, problems and their fixes are logged in the project notes. Two examples:

- **FEIF hyperplane placement (v2).** The split threshold is drawn within the range of the projections. The first version (v1) stopped the trees at depth ≈4.6. Its results are kept in `results/archive_feif_v1`.
- **Missing UMAP outputs.** Rows for which UMAP returns no value fall back to the mean of their neighbours. Counts are logged per run.

## 5. Main results

Test set, mean over 5 seeds. Full tables are in `results/analysis/tables`.

| | ToN-IoT AUC | ToN-IoT Macro-F1 | VeReMi AUC | VeReMi Macro-F1 |
|---|---|---|---|---|
| Paper (Table 2) | 0.993 | – | 0.991 | – |
| M1 | 0.681 | 0.697 | 0.559 | 0.556 |
| M2 | 0.483 | 0.613 | 0.501 | 0.504 |
| M3 | 0.555 | 0.651 | 0.573 | 0.576 |
| M4 | 0.605 | 0.655 | 0.570 | 0.579 |

## 6. Code map

| File | Purpose |
|---|---|
| `src/common.py` | Paths, constants, I/O helpers |
| `src/prepare_veremi.py`, `src/prepare_ton.py` | Build the dataset subsets (sampling seed 42) |
| `src/make_splits.py` | Fixed 80/20 stratified splits |
| `src/texts.py` | RoBERTa log text and TabLLM serialisation |
| `src/embed_roberta.py`, `src/embed_tabllm.py` | Frozen encoders |
| `src/sequences.py`, `src/tcn.py` | Causal windows and self-supervised TCN |
| `src/vae.py` | VAE feature selection (Var(μ) + mean σ, top-16) |
| `src/feif.py` | FEIF (100 trees, depth 10, ε = 0.05) |
| `src/pipeline.py` | Experiment runner: fusion → UMAP → VAE → FEIF → threshold → metrics |
| `src/probe.py`, `src/diagnose.py` | Supplementary analysis |
| `src/bundle.py`, `src/analyze.py`, `src/figure_architecture.py` | Tables and figures |
| `paper/` | IEEE paper source (`main.tex`) and figures |
