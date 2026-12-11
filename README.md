# Measuring the Inversion Threshold of Post-hoc Calibration Methods under Distribution Shift (L01)

**Author:** Emre Şahin (Student ID: 2211051044)  
**Course:** Department of Computer Engineering — Capstone Research Project  
**Supervisor:** Dr. Rifat Kurban

## Overview
This repository implements a leak-free, reproducible evaluation protocol for mapping **Calibration Inversion** ($\Delta\text{ECE} = \text{ECE}_{\text{cal}} - \text{ECE}_{\text{raw}} > 0$) and **ECE–NLL Metric Divergence** across CIFAR-10-C corruptions and severities, alongside **Bidirectional Shift-Adaptive Calibration (TG-SAC v3)** evaluated under strict **Leave-One-Category-Out (LOCO)** cross-validation across three distinct architectures (`ResNet-50`, `WideResNet-28-10`, and `ViT-Small/16`).

## Repository Structure
```text
calibration_inversion/
├── configs/
│   └── experiment.yaml                          # Split, model, corruption, and evaluation configs
├── data/
│   └── splits/
│       └── cifar10_splits_seed42.json           # Deterministic stratified 45k / 5k (2.5k + 2.5k) split
├── src/
│   ├── data/cifar_splits.py                     # CIFAR-10 hold-out & CIFAR-10-C dataset loaders
│   ├── models/backbones.py                      # CIFARResNet50, WideResNet-28-10, ViT-Small/16
│   ├── calibration/methods.py                   # TS, ETS, Isotonic (raw & ε-smoothed), Oracle TS
│   ├── calibration/tg_sac.py                    # ShiftDetector (MMD + D_z + MSP/Ent), v2 Gate, v3 Adaptive Gate
│   ├── evaluation/metrics.py                    # ECE-15, Brier, NLL, AUROC, 1000x paired & cluster bootstrap
│   └── utils/repro.py                           # Seeding, device selection, config utilities
├── scripts/
│   ├── prepare_data.py                          # Verify CIFAR-10 & CIFAR-10-C + deterministic splits
│   ├── train_backbone.py                        # Local training script
│   ├── kaggle_train_*_seed*.ipynb               # Exact SHA-256 matched Kaggle T4 training + caching notebooks
│   ├── cache_logits.py                          # Single-pass logit & penultimate feature caching
│   ├── run_evaluation.py                        # Full 75-subset evaluation, 1000x bootstrap CI, LOCO TG-SAC
│   ├── plot_results.py                          # Per-model heatmaps, severity curves, reliability, shift plots
│   └── compare_architectures.py                 # Cross-architecture tables and 300-DPI synthesis figures
├── checkpoints/<model>_seed<seed>/              # Tracked training logs (train_log.csv, summary.json)
└── results/
    ├── tables/                                  # Per-subset metrics CSVs, severity summaries, JSON diagnostics
    └── figures/                                 # 300-DPI publication figures
```

## Datasets
Raw datasets are excluded via `.gitignore` and can be obtained from:
- **CIFAR-10 (Python binary):** [pankrzysiu/cifar10-python (Kaggle)](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python)
- **CIFAR-10-C (15 corruptions × 5 severities):** [harshadakhatu/cifar-10-c (Kaggle)](https://www.kaggle.com/datasets/harshadakhatu/cifar-10-c) / [Zenodo Official](https://zenodo.org/records/2535967)

Place extracted `cifar-10-batches-py/` and `CIFAR-10-C/` inside `data/raw/`.

## Exact Reproduction Commands (From Cached Logits)
All post-hoc calibration baselines (`ts`, `ets`, `isotonic`, `isotonic_smooth` with $\epsilon = 10^{-3}$) are fitted strictly on the 5,000-image clean hold-out calibration split (`cal_5k.npz`, SHA-256 prefix `d6447bd2df556012`), while dual-regularized temperature selection uses the disjoint `2.5k / 2.5k` sub-split (`cal_t_mask` / `cal_beta_mask`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce per-subset metrics, severity summaries, bootstrap CIs, and LOCO TG-SAC v2/v3 tables
#    Outputs: results/tables/<run_id>_metrics.csv, <run_id>_summary_by_severity.csv,
#             <run_id>_inversion_summary.csv, <run_id>_summary.json
python scripts/run_evaluation.py --model resnet50 --seed 42
python scripts/run_evaluation.py --model wrn28_10 --seed 42
python scripts/run_evaluation.py --model vit_small --seed 42
python scripts/run_evaluation.py --model vit_small --seed 43
python scripts/run_evaluation.py --model vit_small --seed 44

# 2. Reproduce per-model 300-DPI figures (heatmaps, severity curves, reliability diagrams, shift plots)
python scripts/plot_results.py --model resnet50 --seed 42
python scripts/plot_results.py --model wrn28_10 --seed 42
python scripts/plot_results.py --model vit_small --seed 42

# 3. Reproduce cross-architecture comparison tables and 300-DPI synthesis figures
#    Outputs: results/tables/cross_arch_seed42_{overview,summary}.csv
#             results/figures/cross_arch_seed42_{robustness_and_calibration,ece_nll_divergence,shift_predictability}.png
python scripts/compare_architectures.py --seed 42
```

## Key Verified Findings & Diagnostics
- **Per-Subset Provenance:** Every individual subset metric, 95% paired bootstrap confidence interval (`delta_ece`, `delta_brier`, `delta_nll`), `miscls_auroc`, and optimal Oracle temperature (`t_applied` for `method == "oracle_ts"`, e.g. ResNet-50 peak `T_oracle = 5.85` on `impulse_noise`, Severity 5) is recorded in `results/tables/<run_id>_metrics.csv` and summarized in `results/tables/<run_id>_summary.json`.
- **Zero TS ECE Inversion Across Standard Supervised Models:** Standard Temperature Scaling yields `0 / 75` confirmed ECE inversions across all completed models (`ResNet-50`, `WideResNet-28-10`, and 3 seeds of `ViT-Small/16`) because all supervised models become overconfident ($T_{\text{ID}} \in [1.38, 1.85]$) and optimal Oracle temperatures rise monotonically under shift.
- **Bidirectional Shift-Adaptive Calibration (TG-SAC v3, Strict LOCO-CV):** Replacing the damping-only v1/v2 gate with a 2-parameter bidirectional log-saturated scaling law $T_{\text{eff}}(u) = \text{clip}(T_{\text{ID}} \exp(w \log(1 + \kappa u_+)), 1, 10)$ cuts shifted ECE by **54%–70%** relative to TS with `0` inversions across all unseen corruption families—approaching Oracle TS on ECE, Brier, and NLL simultaneously. Feature-space `Shift Score S` leads on CNNs, whereas lightweight streaming `Entropy/MSP Drift` leads on `ViT-Small/16`.
- **Isotonic Regression NLL Diagnostic ($\epsilon$-Smoothing + 95% Bootstrap CI):** Unsmoothed Isotonic Regression (fitted on `cal_5k`) maps ~`1–2%` of shifted true labels to `p = 0`, driving large `log(0)` NLL spikes worse than Raw Softmax. Applying $\epsilon = 10^{-3}$ smoothing removes the `worse than Raw` blow-up, yet smoothed Isotonic still suffers statistically significant NLL degradation relative to TS (95% bootstrap CI) across the vast majority of shifted subsets while ranking best on binned ECE-15.
- **Cluster-Bootstrap Rank Correlation:** To account for shared test images and repeated corruption families across severities, Spearman rank correlations between shift signals and TS $\Delta\text{ECE}$ are reported with 15-corruption cluster-bootstrap 95% confidence intervals rather than naive independence $p$-values.
