# K07 Follow-up Experiment Report: Diploid Meiosis Operator ($n=5$, `seeds 101–105`)

- **Issues**: #37 (design & `seed=101` pilot, PR #38), #40 (`seeds 102–105` expansion to $n=5$)
- **Scope**: Follow-up study candidate (v2 / 2nd report). The arXiv v1 manuscript is untouched.
- **Hardware**: Google Colab NVIDIA L4 (23 GiB), pinned revisions (`Pinkstack/LiliPixel-V1-190M@cd635bfd`, `MongoDB/voyage-4-nano@587d8d6d`, `openai/clip-vit-base-patch32`).
- **Conditioning tensor shape**: Fixed padded length $L = 96$ tokens, $D = 2048$ (founder prompts have 5–7 active tokens; see Issue #39).
- **Runs completed (10 runs total, $n=5$ paired seeds `101–105`)**:
  - `results/k07/K07_meiosis_seed101..105/` ($\lambda = 1.0$, segregation + recombination, 315 individuals / 20 gen each)
  - `results/k07/K07_meiosis_norecomb_seed101..105/` ($\lambda = 0.0$, segregation only / complete linkage, 315 individuals / 20 gen each)
- **Methodological note on per-gamete mutation**: Following Issue #37/#40, standard background mutation (`p=0.10`, $\sigma=0.15$) is applied independently to each gamete prior to fertilization (unchanged from `seed=101` to preserve strict comparability). Thus the per-offspring probability that at least one haplotype mutates is $1 - 0.9^2 = 0.19$ (~1.9× the per-child rate `0.10` in haploid conditions), while the per-haplotype mutation rate remains `0.10`.

---

## 1. Main Comparison Table ($n=5$ Paired Seeds `101–105`, Median [IQR])

| Condition | Operator / $\lambda$ | $V_{20}$ (expr) | $V_{20}$ (hap) | $\rho_{1..10}$ (expr) | $\rho_{1..10}$ (hap) | CLIP Vendi (G20) | Dom. Share (G20) | Het. Mean (G20) | `expr/hap` Ratio (G20) | Block Len Med (All $L=96$) | Block Len Med (Active 5–7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C01_baseline` | Binary Lerp | **0.06** [0.09] | — | 0.4922 [0.0174] | — | 1.28 [0.08] | 0.500 [0.375] | — | — | — | — |
| `K05_token_crossover` | Free token crossover ($p=0.5$) | **349.64** [109.53] | — | 0.9860 [0.0262] | — | 1.76 [0.02] | 0.375 [0.125] | — | — | **1.0** [0.0] (80.0 blk) | **1.0** [0.0] (5.19 blk) |
| `K07_meiosis` | Diploid meiosis ($\lambda = 1$) | **142.19** [26.42] | **316.90** [60.02] | 1.0080 [0.0154] | **0.9873** [0.0050] | **1.75** [0.03] | **0.438** [0.062] | **55.46** [5.66] | **0.4694** [0.0409] | **5.0** [0.0] (13.94 blk) | **4.0** [1.0] (1.53 blk) |
| `K07_meiosis_norecomb` | Diploid meiosis ($\lambda = 0$) | **126.24** [67.43] | **303.63** [62.74] | 1.0071 [0.0299] | **0.9841** [0.0040] | **1.66** [0.09] | 0.562 [0.250] | **48.71** [12.67] | **0.5291** [0.1335] | **96.0** [0.0] (1.00 blk) | **6.0** [0.0] (1.00 blk) |

> **Notes**:
> - `K05_token_crossover` block lengths (both full $L=96$ and active-token-only) were reconstructed exactly across all 5 seeds from `results/block1..5/K05_token_crossover_seed101..105/pedigree.json` (`crossover_seed` + CPU `torch.Generator`).
> - Active-token block lengths for `K07` were computed directly on `mask == True` tokens (`5–7` tokens) from `diploid_features.npz`.

---

## 2. Hypothesis Verdicts ($n=5$)

### H-K07-1 (No Blending Collapse): **SUPPORTED — 5/5 Seeds PASS**
- **Prediction**: Haplotype variance decays by drift only ($\rho_{1..10}^{\mathrm{hap}} \ge 0.95$, diploid Wright–Fisher benchmark $1 - 1/(2N) = 0.9688$), and $V_{20}$ exceeds `C01` by orders of magnitude.
- **Observation ($n=5$)**:
  - `K07_meiosis` ($\lambda=1$): $\rho_{1..10}^{\mathrm{hap}} = \mathbf{0.9873}$ [IQR `0.0050`, range `0.9574–0.9957`, **5/5** $\ge 0.95$]. Median $V_{20}^{\mathrm{expr}} = 142.19$ (**2,402×** `C01` median `0.0592`), $V_{20}^{\mathrm{hap}} = 316.90$. CLIP Vendi `1.75` [0.03] matches `K05` (`1.76` [0.02]).
  - `K07_meiosis_norecomb` ($\lambda=0$): $\rho_{1..10}^{\mathrm{hap}} = \mathbf{0.9841}$ [IQR `0.0040`, range `0.9542–0.9959`, **5/5** $\ge 0.95$]. Median $V_{20}^{\mathrm{expr}} = 126.24$ (**2,132×** `C01`), $V_{20}^{\mathrm{hap}} = 303.63$.
  - **Recombination benefit across $n=5$**: Relative to complete linkage ($\lambda=0$), recombination ($\lambda=1$) reduces seed-to-seed variance (IQR of $V_{20}^{\mathrm{expr}}$: `26.42` vs `67.43`; dominant morph share: `0.438 [0.062]` vs `0.562 [0.250]`), raises CLIP Vendi (`1.75` vs `1.66`), and sustains higher heterozygosity (`55.46` vs `48.71`).

### H-K07-2 (Linkage Preserves Contiguous Founder Blocks): **STRONGLY SUPPORTED — 5/5 Seeds PASS (Both Full $L=96$ and Active Tokens)**
- **Full padded chromosome ($L=96$, Gen 20 median [IQR])**:
  - `K05_token_crossover`: **1.0** [0.0] tokens (mean `1.20`, `80.00` blocks/hap — shattered).
  - `K07_meiosis` ($\lambda=1$): **5.0** [0.0] tokens (mean `6.89`, `13.94` blocks/hap — **5×** median / **5.7×** mean block length vs `K05`).
  - `K07_meiosis_norecomb` ($\lambda=0$): **96.0** [0.0] tokens (mean `96.00`, `1.00` block/hap — complete linkage).
- **Active tokens only (5–7 tokens with `mask == True`, Gen 20 median [IQR])**:
  - `K05_token_crossover`: **1.0** [0.0] tokens (mean `1.13`, `5.19` blocks/hap — almost every active token comes from a different founder).
  - `K07_meiosis` ($\lambda=1$): **4.0** [1.0] tokens (mean `3.78`, `1.53` blocks/hap — **4×** longer intact blocks even within the short active prompt span).
  - `K07_meiosis_norecomb` ($\lambda=0$): **6.0** [0.0] tokens (mean `5.78`, `1.00` block/hap).

### H-K07-3 (Cryptic Genetic Variation Shielded Inside Heterozygotes): **SUPPORTED — 5/5 Seeds PASS**
- Under random diploid mating with $G_{\mathrm{expr}} = (H_a + H_b)/2$, $\mathrm{Var}((H_a + H_b)/2) = \frac{1}{2}\mathrm{Var}(H)$. Across all 5 seeds, roughly half of the genetic variance is continuously shielded inside heterozygotes via a **level shift at Gen 1 followed by parallel drift** through Gen 20:

| Gen ($n=5$ Median [IQR]) | 0 | 1 | 2 | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K07_meiosis` ($\lambda=1$) | 0.9895 [0.0001] | **0.3939** [0.0761] | 0.4215 [0.0849] | 0.4283 [0.0837] | 0.4156 [0.0371] | 0.4931 [0.0478] | **0.4694** [0.0409] |
| `K07_meiosis_norecomb` ($\lambda=0$) | 0.9895 [0.0001] | **0.3939** [0.0758] | 0.4091 [0.0827] | 0.4202 [0.0580] | 0.4624 [0.0289] | 0.4957 [0.0012] | **0.5291** [0.1335] |

- Heterozygosity rises from `9.22` at Gen 0 (within-founder mutation init) to `55.46` [5.66] (`K07_meiosis`) and `48.71` [12.67] (`K07_meiosis_norecomb`) at Gen 20.

---

## 3. Per-Seed Breakdown (`seeds 101–105`)

### `K07_meiosis` ($\lambda = 1$)
| Seed | $V_{20}$ (expr) | $V_{20}$ (hap) | $\rho_{1..10}$ (hap) | `expr/hap` (G20) | Het. Mean (G20) | CLIP Vendi | Dom. Share | Block Med ($L=96$ / Active) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 126.66 | 264.05 | 0.9908 | 0.4797 | 58.87 | 1.79 | 0.438 | 5.0 / 5.0 |
| 102 | 84.12 | 227.70 | 0.9574 | 0.3694 | 44.11 | 1.53 | 0.750 | 6.0 / 3.0 |
| 103 | 153.08 | 326.15 | 0.9873 | 0.4694 | 56.06 | 1.75 | 0.438 | 5.0 / 4.0 |
| 104 | 167.12 | 316.90 | 0.9957 | 0.5274 | 50.40 | 1.72 | 0.438 | 5.0 / 4.0 |
| 105 | 142.19 | 324.07 | 0.9858 | 0.4388 | 55.46 | 1.75 | 0.500 | 5.0 / 5.0 |

### `K07_meiosis_norecomb` ($\lambda = 0$)
| Seed | $V_{20}$ (expr) | $V_{20}$ (hap) | $\rho_{1..10}$ (hap) | `expr/hap` (G20) | Het. Mean (G20) | CLIP Vendi | Dom. Share | Block Med ($L=96$ / Active) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 171.22 | 305.04 | 0.9841 | 0.5613 | 48.71 | 1.77 | 0.438 | 96.0 / 6.0 |
| 102 | 126.24 | 303.63 | 0.9542 | 0.4158 | 60.49 | 1.56 | 0.688 | 96.0 / 5.0 |
| 103 | 100.83 | 242.29 | 0.9811 | 0.4161 | 56.44 | 1.70 | 0.312 | 96.0 / 6.0 |
| 104 | 187.28 | 340.71 | 0.9959 | 0.5497 | 40.10 | 1.66 | 0.562 | 96.0 / 6.0 |
| 105 | 103.79 | 196.16 | 0.9850 | 0.5291 | 43.76 | 1.61 | 0.688 | 96.0 / 6.0 |
