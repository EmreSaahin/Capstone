# Measuring the Inversion Threshold of Post-hoc Calibration Methods under Distribution Shift (L01)

**Author:** Emre Şahin (Student ID: 2211051044)  
**Course:** Department of Computer Engineering — Capstone Research Project  
**Supervisor:** Dr. Rifat Kurban

## Overview
This repository implements a leak-free, reproducible evaluation protocol for mapping **Calibration Inversion** ($\Delta\text{ECE} = \text{ECE}_{\text{cal}} - \text{ECE}_{\text{raw}} > 0$) across CIFAR-10-C corruptions and severities, alongside **Threshold-Gated Shift-Adaptive Calibration (TG-SAC)** evaluated under strict **Leave-One-Category-Out (LOCO)** cross-validation.

## Repository Structure
```text
calibration_inversion/
├── configs/
│   └── experiment.yaml                      # All split, model, corruption, and evaluation configs
├── data/
│   └── splits/
│       └── cifar10_splits_seed42.json       # Deterministic stratified 45k / 5k (2.5k + 2.5k) split
├── src/
│   ├── data/cifar_splits.py                 # CIFAR-10 hold-out & CIFAR-10-C dataset loaders
│   ├── models/backbones.py                  # CIFARResNet50, WideResNet-28-10, ViT-Small/16
│   ├── calibration/methods.py               # TS, ETS (Zhang et al., 2020), Isotonic, Oracle TS
│   ├── calibration/tg_sac.py                # Multi-scale RBF MMD + Logit-Norm + LOCO Gate + Dual-Reg
│   ├── evaluation/metrics.py                # ECE-15, Brier, NLL, AUROC, 1000x paired bootstrap CI
│   └── utils/repro.py                       # Seeding, device selection, config utilities
├── scripts/
│   ├── prepare_data.py                      # Download/verify CIFAR-10 & CIFAR-10-C + build splits
│   ├── train_backbone.py                    # Local MPS/CUDA training script
│   ├── kaggle_train_resnet50_seed42.ipynb   # Exact SHA-256 matched Kaggle GPU training notebook
│   ├── cache_logits.py                      # Single-pass logit & penultimate feature caching
│   ├── run_evaluation.py                    # Full 75-subset calibration, bootstrap & LOCO TG-SAC
│   ├── plot_dataset_samples.py              # CIFAR-10-C progressive corruption showcase
│   ├── plot_training_curves.py              # Loss & accuracy curves
│   └── plot_results.py                      # Heatmaps, severity curves, reliability diagrams, shift plots
├── checkpoints/resnet50_seed42/             # Tracked training logs (train_log.csv, summary.json)
└── results/
    ├── tables/                              # Full per-subset metrics CSV & JSON summaries
    └── figures/                             # 300-DPI publication figures
```

## Datasets
Raw datasets are excluded via `.gitignore` and can be obtained directly from:
- **CIFAR-10 (Python binary):** [pankrzysiu/cifar10-python (Kaggle)](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python)
- **CIFAR-10-C (15 corruptions × 5 severities):** [harshadakhatu/cifar-10-c (Kaggle)](https://www.kaggle.com/datasets/harshadakhatu/cifar-10-c) / [Zenodo Official](https://zenodo.org/records/2535967)

Place extracted `cifar-10-batches-py/` and `CIFAR-10-C/` inside `data/raw/`.

## Reproduction Pipeline
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify datasets and deterministic 45k / 5k (2.5k + 2.5k) hold-out splits
python scripts/prepare_data.py

# 2. Train backbone (or run scripts/kaggle_train_resnet50_seed42.ipynb on Kaggle T4 GPU)
python scripts/train_backbone.py --model resnet50 --seed 42

# 3. Pre-cache logits and penultimate features across cal_5k, clean_test, and 75 CIFAR-10-C subsets
python scripts/cache_logits.py --model resnet50 --seed 42 --ckpt final.pt --mode all

# 4. Run full calibration evaluation, 1,000x paired bootstrap CI, and LOCO TG-SAC
python scripts/run_evaluation.py --model resnet50 --seed 42

# 5. Generate 300-DPI figures
python scripts/plot_results.py --model resnet50 --seed 42
```

## Round 1 Key Findings (ResNet-50, Seed 42 — 75 CIFAR-10-C Subsets)
- **Clean Accuracy & Zero-Leakage Check:** `94.73%` Clean Test (`95.14%` Hold-out Cal-5k); TS (`T = 1.6528`) reduces clean ECE from `0.0358` to `0.0115`.
- **Scratch CNN ECE Inversion Check:** `0 / 75` ECE inversions for Temperature Scaling (mean $\Delta\text{ECE} = -0.0631$), contrasting Hekler et al. (2025) on pretrained ImageNet foundation models and motivating our upcoming pretrained `ViT-Small/16` experiment.
- **ECE–NLL Metric Divergence (Isotonic Regression):** Despite achieving the lowest mean shifted ECE (`0.0881`), Isotonic Regression suffers severe **NLL Inversion in 70 / 75 subsets** (Severity-5 NLL `2.9717` vs. Raw `2.2041`; max $\Delta\text{NLL} = +2.4646$).
- **Test-Time Shift Indicator (RQ3):** Normalized shift score $S = \text{MMD}_{\text{norm}} + \lambda D_z$ correlates with TS $\Delta\text{ECE}$ at **Spearman $\rho = -0.9858$ ($p = 2.53 \times 10^{-58}$)**.
