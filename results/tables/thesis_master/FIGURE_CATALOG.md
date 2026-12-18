# Final Thesis 300-DPI Figure Catalog

All 12 curated figures below are verified at **300 DPI**, visually audited for zero text/legend overlap, and mapped directly to Chapters 5 and 6 of the final Capstone Thesis.

| Fig # | Chapter / Section | File | Resolution | Key Scientific Claim |
| :--- | :--- | :--- | :---: | :--- |
| **Figure 1** | Ch 5.1 — Inversion Mapping | `results/figures/resnet50_seed42_ts_heatmap_delta_ece.png` | `2580×2550` | Fine-grained `15 × 5` $\Delta\text{ECE}$ heatmap confirming `0 / 75` TS inversions on standard supervised models |
| **Figure 2** | Ch 5.1 — Inversion Mapping | `results/figures/resnet50_seed42_reliability_diagrams.png` | `3540×1470` | Clean vs. S5 reliability diagrams showing static TS overconfidence vs. `TG-SAC v3` alignment |
| **Figure 3** | Ch 5.2 — Cross-Arch | `results/figures/cross_arch_seed42_robustness_and_calibration.png` | `4989×1536` | ResNet-50 vs. WRN-28-10 vs. ViT-Small robustness & calibration comparison |
| **Figure 4** | Ch 5.3 — Metric Divergence | `results/figures/cross_arch_seed42_ece_nll_divergence.png` | `4806×1656` | ECE–NLL divergence and Isotonic $\epsilon$-smoothing NLL diagnostic |
| **Figure 5** | Ch 5.4 — Shift Signals | `results/figures/cross_arch_seed42_shift_predictability.png` | `4811×1696` | Unsupervised shift signals vs. TS $\Delta\text{ECE}$ with 15-cluster bootstrap 95% CIs |
| **Figure 6** | Ch 5.5 — 9-Model & Ensembles | `results/figures/multiseed_9model_comparison.png` | `5112×2613` | 9-model 3-seed `Mean ± Std` vs. 3-seed `Deep Ensembles (M=3)` on ECE & NLL |
| **Figure 7** | Ch 5.5 — Compute Frontier | `results/figures/deep_ensemble_vs_tgsac_v3.png` | `4812×3400` | `1× TG-SAC v3` vs. `3× Deep Ensembles` trajectory (`Clean → S5`) + ViT ensemble over-softening finding |
| **Figure 8** | Ch 6.1 — Literature Baselines | `results/figures/week3_baselines_comparison.png` | `5491×2736` | `Spline`, `Tomani` (`437/675` inv), `Yu (NeurIPS'22)`, `TG-SAC v3`, and `50/50 Split Oracle` bar comparison |
| **Figure 9** | Ch 6.1 — Severity Trade-Off | `results/figures/week3_severity_comparison.png` | `5131×2680` | X-shaped static trade-off (`TS`/`Spline` vs. `Tomani`) solved by dynamic `TG-SAC v3` hugging `Split Oracle` |
| **Figure 10** | Ch 6.2 — `N_cal` & Bins | `results/figures/week4_ablation_ncal_and_bins.png` | `5251×2797` | Low-data robustness (`1k–5k`) + ECE binning & `AdaECE-15` rank invariance ($\rho \ge 0.991–1.000$) |
| **Figure 11** | Ch 6.3 — Streaming & EMA | `results/figures/week4_ablation_streaming_ema.png` | `5251×2681` | Real-time `W=32..512` mini-batch vs. online EMA (`-56% to -60%` jitter, `5×–6×` lower NLL overhead) |
| **Figure 12** | Ch 6.5 — Bidirectional Stress | `results/figures/week5_bidirectional_stress_test.png` | `5131×2677` | True inversion regimes (`Regime A: T_ID<1 => w>0`, `Regime B: contraction => w<0` across 36/36 folds) |
