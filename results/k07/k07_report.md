# K07 Follow-up Experiment Report: Diploid Meiosis Operator (`seed=101`)

- **Issue**: #37 (`フォローアップ実験設計: K07 減数分裂オペレーター（二倍体＋分離＋組換え）`)
- **Scope**: Follow-up study candidate (v2 / 2nd report). The arXiv v1 manuscript is untouched.
- **Hardware**: Google Colab NVIDIA L4 (23 GiB), pinned revisions (`Pinkstack/LiliPixel-V1-190M@cd635bfd`, `MongoDB/voyage-4-nano@587d8d6d`, `openai/clip-vit-base-patch32`).
- **Actual conditioning token length**: $L = 96$ tokens (`diploid_features.npz` verified).
- **Runs completed**:
  - `results/k07/K07_meiosis_seed101/` ($\lambda = 1.0$, segregation + recombination, 315 individuals, 20 generations)
  - `results/k07/K07_meiosis_norecomb_seed101/` ($\lambda = 0.0$, segregation only / complete linkage, 315 individuals, 20 generations)

---

## 1. Comparison Table (`seed=101`, $N=16$, $w=0$, 20 Generations)

| Condition | Operator / $\lambda$ | $V_0$ (expr) | $V_{20}$ (expr) | $V_{20}$ (hap) | $\rho_{1..10}$ (expr) | $\rho_{1..10}$ (hap) | $\rho_{0..10}$ (expr / hap) | CLIP Vendi (G20) | Dom. Share (G20) | Het. Mean (G0 → G20) | Block Len Med / Mean (G20, $L=96$) | Blocks / Hap (G20) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C01_baseline` | Binary Lerp | 353.40 | **0.13** | — | 0.4849 | — | 0.5177 / — | 1.28 | 0.688 (`red fox`) | — | — | — |
| `K05_token_crossover` | Free token crossover ($p=0.5$) | 353.40 | **349.64** | — | 0.9364 | — | 0.9566 / — | 1.78 | 0.500 (`yellow chick bird`) | — | **1.0** / 1.20 (IQR 0.0) | 80.00 |
| `K07_meiosis` | Diploid meiosis ($\lambda = 1$) | 355.71 | **126.66** | **264.05** | 1.0147 | **0.9908** | 0.9669 / 0.9881 | **1.79** | **0.438** (`red fox`) | 9.22 → **58.87** | **5.0** / 6.30 | 15.25 |
| `K07_meiosis_norecomb` | Diploid meiosis ($\lambda = 0$) | 355.71 | **171.22** | **305.04** | 1.0071 | **0.9841** | 0.9600 / 0.9823 | **1.77** | **0.438** (`red fox`) | 9.22 → **48.71** | **96.0** / 96.00 | 1.00 |

> **Notes**:
> - `K05_token_crossover` ancestry block lengths were reconstructed exactly at $L=96$ from `results/block1/K05_token_crossover_seed101/pedigree.json` (`crossover_seed` + CPU `torch.Generator`).
> - `K07_meiosis` $V_{20}$ (expr) is **974×** `C01_baseline` (`126.66` vs `0.13`); `K07_meiosis_norecomb` is **1,317×** `C01_baseline` (`171.22` vs `0.13`).

---

## 2. Hypothesis Verdicts (H-K07-1 through H-K07-3)

### H-K07-1 (No Blending Collapse): **SUPPORTED (PASS)**
- **Prediction**: Haplotype variance decays by drift only ($\rho_{1..10}^{\mathrm{hap}} \ge 0.95$, diploid Wright–Fisher benchmark $1 - 1/(2N) = 0.9688$), and $V_{20}$ exceeds `C01` by orders of magnitude.
- **Observation**:
  - `K07_meiosis`: $\rho_{1..10}^{\mathrm{hap}} = \mathbf{0.9908} \ge 0.95$, $V_{20}^{\mathrm{hap}} = 264.05$, $V_{20}^{\mathrm{expr}} = 126.66$ (**974×** `C01`).
  - `K07_meiosis_norecomb`: $\rho_{1..10}^{\mathrm{hap}} = \mathbf{0.9841} \ge 0.95$, $V_{20}^{\mathrm{hap}} = 305.04$, $V_{20}^{\mathrm{expr}} = 171.22$ (**1,317×** `C01`).
  - Phenotypic diversity (CLIP Vendi) matches `K05` (`1.79` / `1.77` vs `1.78`) and strongly exceeds `C01` (`1.28`), with lower dominant morph concentration (`0.438` vs `0.688`).

### H-K07-2 (Linkage Preserves Contiguous Founder Blocks): **STRONGLY SUPPORTED (PASS)**
- **Prediction**: `K07` preserves longer contiguous founder-origin blocks than free-recombination `K05`.
- **Observation** (Gen 20, $L=96$):
  - `K05_token_crossover`: median **1.0** token (mean `1.20`, `80.0` blocks/haplotype — shattered to near single-token dust).
  - `K07_meiosis` ($\lambda=1$): median **5.0** tokens (mean `6.30`, `15.25` blocks/haplotype — **5×** median / **5.25×** mean block length vs `K05`).
  - `K07_meiosis_norecomb` ($\lambda=0$): median **96.0** tokens (mean `96.00`, `1.00` block/haplotype — complete whole-chromosome linkage).

### H-K07-3 (Cryptic / Hidden Genetic Variation): **SUPPORTED WITH CLEAR MECHANISM**
- **Prediction**: Expressed variance $V_t^{\mathrm{expr}}$ drops relative to haplotype variance $V_t^{\mathrm{hap}}$ due to additive diploid averaging $G_{\mathrm{expr}} = (H_a + H_b)/2$ hiding variation inside heterozygotes.
- **Observation** (`expr_to_hap_var_ratio` $= V_t^{\mathrm{expr}} / V_t^{\mathrm{hap}}$ by generation):

| Gen | 0 | 1 | 2 | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K07_meiosis` ($\lambda=1$) | 0.9895 | **0.3949** | 0.3151 | 0.4283 | 0.4156 | 0.6013 | **0.4797** |
| `K07_meiosis_norecomb` ($\lambda=0$) | 0.9895 | **0.3949** | 0.3151 | 0.4456 | 0.4153 | 0.5742 | **0.5613** |

- **Mechanistic note**: Under random diploid mating with independent haplotypes $H_a, H_b$, $\mathrm{Var}((H_a + H_b)/2) = \frac{1}{2}\mathrm{Var}(H)$. Thus the ratio drops sharply from `0.9895` at Gen 0 (within-founder initialization) to `0.3949` at Gen 1 (first inter-founder fertilization) and remains near $\approx 0.4\text{–}0.56$ through Gen 20. Consequently, **over Gen 0–20**, expressed variance drops much further than haplotype variance (`-64.4%` vs `-25.8%` in `K07_meiosis`; $\rho_{0..10}^{\mathrm{expr}} = 0.9669 < \rho_{0..10}^{\mathrm{hap}} = 0.9881$), while **after Gen 1**, both curves drift in parallel ($\rho_{1..10}^{\mathrm{expr}} \approx 1.01$, $\rho_{1..10}^{\mathrm{hap}} \approx 0.99$) with ~50% of genetic variance continuously shielded inside heterozygotes (`het_mean`: `9.22 → 58.87` in `K07_meiosis`, `9.22 → 48.71` in `K07_meiosis_norecomb`).

---

## 3. Recommendation for Next Step
All three hypotheses (H-K07-1, H-K07-2, H-K07-3) show a clean, strong signal at `seed=101`, and `K07_meiosis` vs `K07_meiosis_norecomb` cleanly separates recombination ($\lambda=1$) from pure segregation ($\lambda=0$). Ready to expand to paired seeds `102–105` on approval.
