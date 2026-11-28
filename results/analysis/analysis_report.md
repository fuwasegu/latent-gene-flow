# Statistical Analysis & §10.4 #3 Model Discrimination Report

Total runs analyzed: **96** (90 core `18 × 5` + 4 Block 1 supplementary `K03/K04/F01/F02` + 2 N-scaling `N08/N64`).

## 1. Core Conditions Summary (Gen 20, `n=5`, Median [IQR])

| Condition | $V_t$ (med [IQR]) | `geno_vendi` | `clip_vendi` | `color_dist` | `wild_share` | `dom_share` |
|---|---:|---:|---:|---:|---:|---:|
| `C01_baseline` | 0.06 [0.09] | 1.00 [0.00] | 1.28 [0.08] | 0.0088 | 0.00 | 0.50 |
| `C02_outcross` | 0.07 [0.06] | 1.00 [0.00] | 1.20 [0.03] | 0.0065 | 0.00 | 0.81 |
| `C03_novelty` | 0.16 [0.01] | 1.00 [0.00] | 1.25 [0.07] | 0.0082 | 0.00 | 0.56 |
| `C04_novelty_arch` | 0.17 [0.01] | 1.00 [0.00] | 1.24 [0.06] | 0.0082 | 0.00 | 0.44 |
| `C05_flow25` | 16.56 [1.36] | 1.10 [0.00] | 1.62 [0.10] | 0.0195 | 1.00 | 0.25 |
| `C06_flow25_outcross` | 14.86 [2.86] | 1.10 [0.02] | 1.67 [0.01] | 0.0210 | 1.00 | 0.31 |
| `C07_flow25_novelty` | 13.38 [2.70] | 1.09 [0.02] | 1.64 [0.05] | 0.0165 | 1.00 | 0.25 |
| `C08_flow25_novelty_arch` | 14.16 [2.37] | 1.09 [0.01] | 1.67 [0.04] | 0.0194 | 1.00 | 0.31 |
| `C09_outcross_novelty` | 0.15 [0.05] | 1.00 [0.00] | 1.21 [0.02] | 0.0060 | 0.00 | 0.69 |
| `C10_outcross_novelty_arch` | 0.15 [0.05] | 1.00 [0.00] | 1.21 [0.01] | 0.0061 | 0.00 | 0.75 |
| `C11_flow25_novelty_randpair` | 15.99 [2.28] | 1.10 [0.01] | 1.68 [0.10] | 0.0183 | 1.00 | 0.19 |
| `C12_flow25_novelty_arch_randpair` | 16.16 [1.06] | 1.10 [0.01] | 1.65 [0.07] | 0.0170 | 1.00 | 0.19 |
| `S01_flow10` | 3.29 [0.42] | 1.03 [0.00] | 1.51 [0.03] | 0.0156 | 0.88 | 0.25 |
| `S02_flow40` | 37.67 [1.39] | 1.21 [0.00] | 1.83 [0.07] | 0.0226 | 1.00 | 0.19 |
| `K01_asexual_mut` | 90766.98 [2831.59] | 15.91 [0.01] | 2.22 [0.06] | 0.0254 | 0.00 | 0.25 |
| `K02_high_mut` | 115.45 [13.72] | 1.70 [0.07] | 1.58 [0.13] | 0.0178 | 0.00 | 0.44 |
| `K05_token_crossover` | 349.64 [109.53] | 1.87 [0.50] | 1.76 [0.02] | 0.0279 | 0.00 | 0.38 |
| `K06_extrapolation` | 35.17 [129.46] | 1.15 [0.23] | 1.44 [0.22] | 0.0290 | 0.00 | 0.88 |

## 2. Claim C1 — Blending Decay Rate & $N$-Scaling

- Exact blending expectation for $\alpha \in \{0.35, 0.50, 0.65\}$: $\mathbb{E}[\alpha^2 + (1-\alpha)^2] = 0.5300$.
- Finite-$N$ blending prediction $(1-1/N)\mathbb{E}[\alpha^2+(1-\alpha)^2]$: $N=8 \to 0.4637$, $N=16 \to 0.4969$, $N=64 \to 0.5217$.

| Condition | $\rho_{1..10}$ med [IQR] | $R^2$ (med) | $\rho_{1..8}$ med [IQR] |
|---|---:|---:|---:|
| `C01_baseline` | 0.4922 [0.0174] | 0.9886 | 0.4816 [0.0400] |
| `C02_outcross` | 0.3864 [0.0377] | 0.9628 | 0.3376 [0.0229] |
| `C03_novelty` | 0.4798 [0.0093] | 0.9890 | 0.4358 [0.0260] |
| `C04_novelty_arch` | 0.4617 [0.0207] | 0.9851 | 0.4352 [0.0393] |
| `C09_outcross_novelty` | 0.4497 [0.0119] | 0.9310 | 0.3769 [0.0189] |
| `C10_outcross_novelty_arch` | 0.4512 [0.0099] | 0.9332 | 0.3769 [0.0145] |
| `K05_token_crossover` | 0.9860 [0.0262] | 0.2946 | 0.9749 [0.0033] |
| `K06_extrapolation` | 0.9334 [0.0623] | 0.6944 | 0.9285 [0.0389] |

### $N$-Scaling (`C01_baseline`, `seed=101`)

| $N$ | $V_0 \to V_5 \to V_{10} \to V_{20}$ | $\rho_{1..10}$ (obs) | $\rho_{\text{blend}}$ (theory) | $\rho_{\text{WF}}$ (drift only) |
|---:|---|---:|---:|---:|
| 8 | 353.4 → 1.61 → 0.04 → 0.07 | 0.4032 | 0.4637 | 0.8750 |
| 16 | 353.4 → 12.09 → 0.39 → 0.13 | 0.4849 | 0.4969 | 0.9375 |
| 64 | 353.4 → 8.07 → 0.47 → 0.09 | 0.5164 | 0.5217 | 0.9844 |

> *Note on $N=8$*: The single-seed fit $\rho_{1..10}=0.4032$ sits slightly below the theoretical blending rate $0.4637$ ($\Delta=-0.0605$), reflecting small-sample stochasticity and earlier arrival at the mutation floor ($V_{10}=0.04$). In contrast, $N=16$ ($0.4849$ vs. $0.4969$) and $N=64$ ($0.5164$ vs. $0.5217$) match blending theory within $2.5\%$, while diverging sharply from Wright-Fisher drift ($0.8750\text{--}0.9844$).

## 3. Claim C2 — §10.4 #3 Model Discrimination ($w \in \{0.10, 0.25, 0.40\}$, `n=5`)

Observed equilibrium $V_{\text{eq}}$ (gen 10–20 mean across `n=5`): `w=0.10`: **3.24**, `w=0.25`: **16.60**, `w=0.40`: **37.36** (scale-free ratios to `w=0.10`: **1.00 : 5.12 : 11.52**).

Implied $V_{\text{ext}}$ under M3/M4 independently at each $w$: 193.7 (`w=0.10`), 191.3 (`w=0.25`), 191.7 (`w=0.40`).

| Model | Predicted Ratios (`0.10 : 0.25 : 0.40`) | Fitted $V_{\text{ext}}$ | $R^2$ | MAPE (%) |
|---|---|---:|---:|---:|
| `M1_mendelian_island_haploid` | 1.00 : 1.17 : 1.22 | 23.3 | 0.1957 | 171.11% |
| `M1_mendelian_island_diploid` | 1.00 : 1.09 : 1.11 | 21.2 | 0.1092 | 177.49% |
| `M2_blending_indiv_replace` | 1.00 : 2.20 : 3.15 | 55.2 | 0.8148 | 85.42% |
| `M3_blending_ternary_hybrid` | 1.00 : 5.18 : 11.64 | 191.7 | 1.0000 | 0.42% |
| `M4_friedkin_johnsen` | 1.00 : 5.18 : 11.64 | 191.7 | 1.0000 | 0.42% |

## 4. Factorial Effects (2×2×3, 60 runs, `n=5`) & H5 Archive Test

| Metric | A=0 med [IQR] | A=0.25 med [IQR] | A $p$ (MWU) | B within A=1 $p$ | C within A=1 $p$ (KW) | H5 (Arch − Nov) med [IQR] | H5 $p$ (Wilcoxon) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V_t` | 0.136 [0.057] | 15.753 [2.765] | 3.02e-11 | 0.008 | 0.607 | -0.0008 [0.7193] | 0.395 |
| `geno_vendi` | 1.001 [0.001] | 1.099 [0.016] | 3.02e-11 | 0.007 | 0.625 | -0.0000 [0.0049] | 0.352 |
| `clip_vendi` | 1.217 [0.045] | 1.663 [0.066] | 3.02e-11 | 0.901 | 0.722 | -0.0021 [0.0206] | 0.829 |
| `color_dist` | 0.006 [0.003] | 0.018 [0.004] | 2.87e-10 | 0.481 | 0.213 | -0.0000 [0.0007] | 0.922 |
| `dom_share` | 0.656 [0.312] | 0.250 [0.125] | 1.24e-10 | 0.282 | 0.476 | +0.0000 [0.0625] | 0.615 |

## 5. Claim C3 & C4 Paired Contrasts (`n=5`, Wilcoxon signed-rank)

| Contrast | Metric | A med | B med | Ratio A/B (med [min–max]) | Wilcoxon $p$ |
|---|---|---:|---:|---:|---:|
| `K02_vs_C05_Vt` | `geno_euclid_var` | 115.447 | 16.563 | 7.1× [5.7–8.6] | 0.0625 |
| `K02_vs_C05_clip_vendi` | `pheno_clip_vendi` | 1.578 | 1.625 | 0.9× [0.8–1.1] | 0.4375 |
| `K02_vs_C05_wild_share` | `wild_share_mean` | 0.997 | 0.000 | — | 0.0625 |
| `K01_vs_C05_Vt` | `geno_euclid_var` | 90766.982 | 16.563 | 5358.6× [5139.3–6230.9] | 0.0625 |
| `K05_vs_C01_Vt` | `geno_euclid_var` | 349.636 | 0.059 | 7707.1× [1928.6–14692.5] | 0.0625 |
| `K05_vs_C01_clip_vendi` | `pheno_clip_vendi` | 1.763 | 1.278 | 1.4× [1.2–1.5] | 0.0625 |
| `K06_vs_C01_Vt` | `geno_euclid_var` | 35.168 | 0.059 | 537.8× [269.1–12747.4] | 0.0625 |
| `K06_vs_C01_clip_vendi` | `pheno_clip_vendi` | 1.439 | 1.278 | 1.1× [1.1–1.3] | 0.0625 |

> *Note on Wilcoxon $p$-values at $n=5$*: For a two-sided exact Wilcoxon signed-rank test with $n=5$ paired seeds, $p = 2 \times 2^{-5} = 0.0625$ is the **theoretical minimum attainable $p$-value** (achieved when all 5/5 seeds agree in sign). Paired contrasts at $n=5$ should therefore be interpreted via effect sizes (ratios and medians) and 5/5 directional consistency rather than an $\alpha=0.05$ cutoff.

## 6. CLIP Dominance Asymmetry (Mean across gens 1..20, `n=5`)

| Condition | `dom_asymmetry` (med [IQR]) | `parent_dist_ratio` (med [IQR]) |
|---|---:|---:|
| `C01_baseline` | 0.2229 [0.0189] | 0.9997 [0.0174] |
| `C05_flow25` | 0.1908 [0.0038] | 1.0280 [0.0434] |
| `S01_flow10` | 0.1900 [0.0023] | 1.0353 [0.0090] |
| `S02_flow40` | 0.1764 [0.0104] | 1.0108 [0.0688] |
| `K02_high_mut` | 0.2079 [0.0203] | 1.0546 [0.0198] |
| `K05_token_crossover` | 0.3296 [0.0260] | 1.0518 [0.0635] |
| `K06_extrapolation` | 0.3790 [0.0837] | 1.1877 [0.0997] |
