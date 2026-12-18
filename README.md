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
│   ├── calibration/shift_baselines.py           # Spline (ICLR'21), Tomani (CVPR'21), Yu MD-TS (NeurIPS'22), Split Oracle
│   ├── calibration/tg_sac.py                    # ShiftDetector (MMD + D_z + MSP/Ent), v2 Gate, v3 Adaptive Gate
│   ├── evaluation/metrics.py                    # ECE-10/15/30, AdaECE-15, Brier, NLL, AUROC, paired & cluster bootstrap
│   └── utils/repro.py                           # Seeding, device selection, config utilities
├── scripts/
│   ├── prepare_data.py                          # Verify CIFAR-10 & CIFAR-10-C + deterministic splits
│   ├── train_backbone.py                        # Local training script
│   ├── kaggle_train_*_seed*.ipynb               # 9 exact SHA-256 matched Kaggle T4 training + caching notebooks
│   ├── cache_logits.py                          # Single-pass logit & penultimate feature caching
│   ├── cache_tomani_val.py                      # 4-level Gaussian perturbation caching on cal_5k (Tomani CVPR'21)
│   ├── run_evaluation.py                        # Full 75-subset evaluation, 1000x bootstrap CI, LOCO TG-SAC
│   ├── plot_results.py                          # Per-model heatmaps, severity curves, reliability, shift plots
│   ├── compare_architectures.py                 # Seed-42 cross-architecture tables and 300-DPI synthesis figures
│   ├── run_multiseed_and_ensembles.py           # 9-model 3-seed Mean±Std synthesis & 3-seed Deep Ensembles (M=3)
│   ├── run_week3_step1_spline.py                # Spline Calibration (Gupta et al., ICLR 2021)
│   ├── run_week3_step2_tomani.py                # Perturbation TS (Tomani et al., CVPR 2021)
│   ├── run_week3_step3_yu.py                    # Multi-Domain Regression TS (Yu et al., NeurIPS 2022, LOCO)
│   ├── run_week3_step4_split_oracle.py          # Leak-free 50/50 2-fold Split Oracle TS verification
│   ├── summarize_week3.py                       # Unified 9-model baselines synthesis table & 2 × 300-DPI figures
│   ├── run_week4_step1_ncal_ablation.py         # Calibration set size ablation (N_cal in {1k, 2k, 5k})
│   ├── run_week4_step2_bins_ablation.py         # ECE bin count (M in {10, 15, 30}) & equal-mass AdaECE-15 ablation
│   ├── run_week4_step3_streaming_ablation.py    # Real-time streaming windows (W=32..512) & Online EMA ablation
│   ├── run_week4_step4_stat_tests.py            # Cluster-15 & subset-level Sign/Wilcoxon tests + BH-FDR (q < 0.05)
│   ├── plot_week4_ablations.py                  # 2 × 300-DPI ablation synthesis figures
│   ├── run_week5_step1_bidirectional_stress.py  # Bidirectional w > 0 & w < 0 inversion stress test (B=1000, LOCO)
│   └── build_thesis_master_tables.py            # Cross-file numerical audit (8/8 checks) & Master Thesis Tables 1–8
├── checkpoints/<model>_seed<seed>/              # Tracked training logs (train_log.csv, summary.json)
└── results/
    ├── tables/                                  # Per-subset metrics CSVs, severity summaries, JSON diagnostics
    │   └── thesis_master/                       # Audited Master Tables 1–8, audit_report.json, FIGURE_CATALOG.md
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

# 1. Reproduce per-subset metrics, severity summaries, bootstrap CIs, and LOCO TG-SAC v2/v3 tables (all 9 models)
for model in resnet50 wrn28_10 vit_small; do
  for seed in 42 43 44; do
    python scripts/run_evaluation.py --model "$model" --seed "$seed"
    python scripts/plot_results.py --model "$model" --seed "$seed"
  done
done

# 2. Reproduce Seed-42 cross-architecture comparison & 9-model multi-seed + 3-seed Deep Ensembles (M=3)
python scripts/compare_architectures.py --seed 42
python scripts/run_multiseed_and_ensembles.py

# 3. Reproduce literature baselines (Spline, Tomani, Yu MD-TS, 50/50 Split Oracle) & unified synthesis
python scripts/run_week3_step1_spline.py
python scripts/cache_tomani_val.py
python scripts/run_week3_step2_tomani.py
python scripts/run_week3_step3_yu.py
python scripts/run_week3_step4_split_oracle.py
python scripts/summarize_week3.py

# 4. Reproduce ablations (N_cal, ECE bins/AdaECE, Streaming/EMA) & BH-FDR statistical tests
python scripts/run_week4_step1_ncal_ablation.py
python scripts/run_week4_step2_bins_ablation.py
python scripts/run_week4_step3_streaming_ablation.py
python scripts/run_week4_step4_stat_tests.py
python scripts/plot_week4_ablations.py

# 5. Reproduce bidirectional (w > 0 / w < 0) inversion stress test & audited Master Thesis Tables 1–8
python scripts/run_week5_step1_bidirectional_stress.py
python scripts/build_thesis_master_tables.py
```

## Key Verified Findings & Diagnostics (All 9 Models, 675 Shifted Subsets)
- **Per-Subset Provenance:** Every individual subset metric, 95% paired bootstrap confidence interval (`delta_ece`, `delta_brier`, `delta_nll`), `miscls_auroc`, and optimal Oracle temperature (`t_applied` for `method == "oracle_ts"`) is recorded across all 9 models (`{resnet50, wrn28_10, vit_small} × seeds {42, 43, 44}`) in `results/tables/<run_id>_metrics.csv` and summarized in `results/tables/multiseed_9model_summary.csv` and `results/tables/week3_baselines_summary.csv`.
- **Bidirectional Shift-Adaptive Calibration (TG-SAC v3, Strict LOCO-CV):** Replacing the damping-only v1/v2 gate with a 2-parameter bidirectional log-saturated scaling law $T_{\text{eff}}(u) = \text{clip}(T_{\text{ID}} \exp(w \log(1 + \kappa u_+)), 1, 10)$ cuts shifted ECE by **56%–72%** relative to TS with **`0 / 675` inversions** across all unseen corruption families (`ResNet-50`: `0.1120 → 0.0315`; `WRN-28-10`: `0.1166 → 0.0346`; `ViT-Small`: `0.0492 → 0.0215`), approaching leak-free Oracle TS on ECE, Brier, and NLL simultaneously. Feature-space `Shift Score S` leads on all `6 / 6` CNN runs, whereas lightweight streaming `Entropy/MSP Drift` leads on all `3 / 3` ViT runs.
- **1× Single-Model TG-SAC v3 vs. 3× Deep Ensembles (`M = 3`):** A single model with `TG-SAC v3` achieves **3.0×–3.3× lower shifted ECE** on CNNs (`0.0315` vs `0.1031` ResNet; `0.0346` vs `0.1023` WRN) and **41% lower ECE** on ViT (`0.0215` vs `0.0362`) than a 3× compute `Deep Ensemble (Raw)`. Combining `Deep Ensemble + v3-S` on CNNs beats single-model Oracle NLL (`0.7327` ResNet, `0.6958` WRN, `0` inv), while on ViT ensembles averaging already softens confidence so member-level `v3` triggers over-softening inversion (`12–14 / 75`) and `ens_member_ts` is optimal (`0.0173` ECE, `0 / 75` inv).
- **Static-Temperature Trade-Off & Literature Baselines:**
  - **Spline Calibration (Gupta et al., ICLR 2021):** Best Clean ECE across all 3 architectures (`0.0046–0.0071`) with `0 / 675` inversions, yet remains severely overconfident under shift (`0.1027` ResNet, `0.1044` WRN, `0.0381` ViT — 3× worse than `TG-SAC v3` on CNNs).
  - **Perturbation TS (Tomani et al., CVPR 2021):** High static temperature (`T ≈ 2.97–3.96`) improves Severity-5 ECE over plain TS (`0.135–0.161` vs `0.213`), but triggers catastrophic underconfidence inversion on Clean (`9 / 9`, `100%`) and shifted subsets (**`437 / 675`**, `64.7%`).
  - **Multi-Domain Regression TS (Yu et al., NeurIPS 2022, Strict LOCO-CV):** Strong dynamic baseline (`0.032–0.035` CNN, `0.023–0.027` ViT), yet un-saturated linear regression extrapolates sharply on unseen extreme shifts (`impulse_noise` S5: `T = 4.44`, `max_ECE = 0.229`, `1` confirmed inversion on ViT) and drifts on Clean (`0.0119` vs `0.0092`). Our 2-parameter log-saturated `TG-SAC v3` outperforms 5-feature Ridge (`Yu Multi-5D`) across all 3 architectures with `0 / 675` inversions and `38–43%` lower ViT tail ECE.
  - **50/50 Split Oracle TS Verification:** Disjoint 2-fold out-of-sample Oracle TS matches full-subset `oracle_ts` within `|ΔECE| ≤ 0.00008` and `ΔNLL ≤ 0.00012` (`|T_A - T_B| ≈ 0.03`), confirming negligible in-sample optimism bias.
- **Ablation Studies & Statistical Hypothesis Tests (BH-FDR $q < 0.05$):**
  - **Low-Data Calibration Robustness ($N_{\text{cal}} \in \{1\text{k}, 2\text{k}, 5\text{k}\}$):** Dropping $N_{\text{cal}}$ from `5k → 1k` degrades `Isotonic Smooth` severely (`ΔNLL = +0.144 to +0.244`, ViT AUROC `-4.8%`), whereas `TG-SAC v3` remains invariant within `ΔNLL ≤ 0.0030` (`+0.0001` ECE on ViT, `0 / 675` worse than Raw).
  - **ECE Binning Invariance ($M \in \{10, 15, 30\}$ + Equal-Mass `AdaECE-15`):** Method rankings across 11 methods achieve Spearman $\rho = 1.000$ on ResNet-50 and ViT-Small ($\rho \ge 0.991$ on WRN-28-10; subset-level $\rho \ge 0.984$).
  - **Real-Time Streaming & Online EMA (`W = 32..512`, $\gamma = 0.2$):** With $W = 32$ logit-only mini-batches (312× smaller than offline batch) and $O(1)$ scalar EMA, `TG-SAC v3` stays within `ΔNLL ≤ +0.0011` (`+0.00028` on ViT) of offline batch while cutting temperature jitter by **56%–60%** (`0 / 675` worse than Raw).
  - **Cluster-15 Paired Sign/Wilcoxon Tests + BH-FDR:** Aggregated across the 15 independent corruption families, `TG-SAC v3` significantly outperforms every static baseline (`TS`, `ETS`, `Iso Smooth`, `Spline`, `Tomani`) and `3× Deep Ensemble Raw` on ECE ($q \le 0.028$, $q = 0.00014$ for `15/15` wins). The Architectural Signal Law on NLL is statistically verified: `v3-S > v3-Ent` on ResNet-50 (`14/15`, $q = 0.00033$) and WRN-28-10 (`12/15`, $q = 0.0070$), flipping significantly to `v3-Ent > v3-S` on ViT-Small (`11/15`, $q = 0.0238$), where `v3-Ent` also significantly beats `Yu Multi-5D` (`12/15`, $q = 0.0108$).
- **Isotonic Regression NLL Diagnostic & Cluster-Bootstrap CIs:** Unsmoothed Isotonic maps ~`1–2%` of shifted true labels to `p = 0` (`log(0)` blow-up); $\epsilon = 10^{-3}$ smoothing eliminates `worse than Raw` blow-ups (`0 / 675`), yet smoothed Isotonic still loses significantly to TS on NLL (`95%` bootstrap CI). All Spearman rank correlations use 15-corruption cluster-bootstrap 95% confidence intervals rather than naive independence $p$-values.
- **Bidirectional Inversion Stress Test & Cross-File Numerical Audit:** Under Regime A (`T_ID < 1`, Hekler et al. 2025 underconfident regime), static TS triggers `178 / 675` confirmed ECE inversions while `TG-SAC v3` learns $w > 0$ (`+0.21 to +1.15`) to cut shifted ECE by **56%–72%** (`0.112→0.032` ResNet, `0.117→0.035` WRN, `0.049→0.021` ViT). Under Regime B (shift logit contraction), static TS triggers `601 / 675` (`89%`) confirmed inversions while `TG-SAC v3` automatically learns strictly negative $w < 0$ (`-0.08 to -0.13`) across all `36 / 36` LOCO folds, cutting TS ECE by **47%–74%** without degrading Clean calibration. An automated `8 / 8` cross-file numerical audit (`results/tables/thesis_master/audit_report.json`) verifies exact `0.0` discrepancy across all experiments, exporting Master Thesis Tables 1–8 and the 12-figure 300-DPI catalog.
