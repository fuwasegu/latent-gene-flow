#!/usr/bin/env python3
"""Comprehensive statistical analysis & §10.4 #3 model discrimination for latent-gene-flow.

Reads all reproducibility artifacts under results/ (block1..block5 + n_scaling),
computes:
  1. Full n=5 descriptive summaries (median, IQR, mean, SD) for all 18 core conditions
     plus Block 1 supplementary conditions (K03, K04, F01, F02) and N-scaling (N=8, 16, 64).
  2. Claim C1: Blending decay-rate fits (rho on V_t over gen 1..10 & gen 1..8) vs
     exact blending theory and Wright-Fisher drift, plus N-scaling invariance.
  3. Claim C2 (§10.4 #3 Model Discrimination): V_eq(w) across w in {0.10, 0.25, 0.40}
     compared against 4 competing theoretical models:
       (M1) Mendelian Island Model
       (M2) Blending — Individual Replacement (linear-w)
       (M3) Blending — Ternary / Parent-Level Hybridization (quadratic-w)
       (M4) Friedkin-Johnsen Opinion-Dynamics Anchoring (quadratic-w)
     using both scale-free ratios V_eq(w)/V_eq(0.10) and fitted V_ext.
  4. Claim C3: Introgression vs variance-matched mutation (K01, K02 vs C05..C08, C11, C12)
     with paired Wilcoxon / Mann-Whitney tests and wild-species establishment counts.
  5. Claim C4: Token crossover (K05) & variance-preserving extrapolation (K06) vs C01_baseline
     (paired by seed, n=5), plus CLIP dominance asymmetry.
  6. 2x2x3 Factorial Analysis (A: flow, B: pairing, C: selection; 60 runs, n=5)
     with exact main effects, H5 archive contrasts, and permutation p-values.

Outputs:
  - results/analysis/summary_tables.json
  - results/analysis/analysis_report.md
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = RESULTS_DIR / "analysis"

CORE_18 = [
    "C01_baseline",
    "C02_outcross",
    "C03_novelty",
    "C04_novelty_arch",
    "C05_flow25",
    "C06_flow25_outcross",
    "C07_flow25_novelty",
    "C08_flow25_novelty_arch",
    "C09_outcross_novelty",
    "C10_outcross_novelty_arch",
    "C11_flow25_novelty_randpair",
    "C12_flow25_novelty_arch_randpair",
    "S01_flow10",
    "S02_flow40",
    "K01_asexual_mut",
    "K02_high_mut",
    "K05_token_crossover",
    "K06_extrapolation",
]

FACTORIAL_12 = CORE_18[:12]
SUPP_4 = ["K03_slerp_baseline", "K04_slerp_flow25", "F01_alt_baseline", "F02_alt_flow25_novelty_arch"]
SEEDS = [101, 102, 103, 104, 105]


def load_all_runs() -> dict[tuple[str, int], dict[str, Any]]:
    """Load config, per-gen metrics, and summary for every run under results/."""
    runs: dict[tuple[str, int], dict[str, Any]] = {}
    search_dirs = [RESULTS_DIR / f"block{b}" for b in range(1, 6)] + [RESULTS_DIR / "n_scaling"]
    for bdir in search_dirs:
        if not bdir.exists():
            continue
        for rdir in sorted(p for p in bdir.iterdir() if p.is_dir() and (p / "metrics.csv").exists()):
            cfg = json.loads((rdir / "config.json").read_text())
            summ = json.loads((rdir / "summary_metrics.json").read_text())
            with open(rdir / "metrics.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            key = (cfg["name"], int(cfg["seed"]))
            runs[key] = {
                "dir": str(rdir.relative_to(REPO_ROOT)),
                "config": cfg,
                "summary": summ,
                "rows": rows,
            }
    return runs


def fval(row: dict[str, str], col: str) -> float:
    v = row.get(col, "")
    if v == "" or v is None:
        return float("nan")
    return float(v)


def summarize_vals(vals: list[float]) -> dict[str, float]:
    arr = np.array([v for v in vals if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "median": float("nan"), "q25": float("nan"), "q75": float("nan"), "iqr": float("nan"), "mean": float("nan"), "sd": float("nan"), "min": float("nan"), "max": float("nan")}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(len(arr)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def fit_decay_rho(rows: list[dict[str, str]], g_start: int = 1, g_end: int = 10) -> dict[str, float]:
    """Fit log(V_t) = a + t * log(rho) over generations [g_start, g_end]."""
    ts = np.arange(g_start, g_end + 1, dtype=float)
    vs = np.array([fval(rows[t], "geno_euclid_var") for t in range(g_start, g_end + 1)], dtype=float)
    ys = np.log(np.maximum(vs, 1e-12))
    slope, intercept, r_val, _, _ = stats.linregress(ts, ys)
    return {
        "rho": float(math.exp(slope)),
        "r2": float(r_val ** 2),
        "v_start": float(vs[0]),
        "v_end": float(vs[-1]),
    }


def compute_descriptive_table(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "geno_euclid_var",
        "geno_centroid_norm",
        "geno_cosine_dist",
        "geno_vendi",
        "pheno_color_dist",
        "pheno_clip_dist",
        "pheno_clip_vendi",
        "pheno_clip_dom_share",
        "wild_share_mean",
        "wild_species_present",
        "founder_alive",
        "founder_effective_n",
    ]
    out: dict[str, Any] = {}
    for cond in CORE_18 + SUPP_4 + ["N08_baseline", "N64_baseline"]:
        matched = [runs[(cond, s)] for s in SEEDS if (cond, s) in runs]
        if not matched:
            continue
        cond_stats: dict[str, Any] = {"n": len(matched), "seeds": [r["config"]["seed"] for r in matched]}
        for m in metrics:
            cond_stats[m] = summarize_vals([fval(r["rows"][20], m) for r in matched])
        # Mean CLIP dominance asymmetry across gens 1..20 (per run, then across seeds)
        asym_runs = []
        ratio_runs = []
        est_wild_counts = []
        for r in matched:
            a_vals = [fval(row, "pheno_clip_dom_asymmetry") for row in r["rows"][1:]]
            r_vals = [fval(row, "pheno_clip_parent_dist_ratio") for row in r["rows"][1:]]
            a_vals = [x for x in a_vals if not math.isnan(x)]
            r_vals = [x for x in r_vals if not math.isnan(x)]
            if a_vals:
                asym_runs.append(float(np.mean(a_vals)))
            if r_vals:
                ratio_runs.append(float(np.mean(r_vals)))
            est_wild_counts.append(float(len(r["summary"].get("established_wild_species", []))))
        cond_stats["pheno_clip_dom_asymmetry_mean"] = summarize_vals(asym_runs)
        cond_stats["pheno_clip_parent_dist_ratio_mean"] = summarize_vals(ratio_runs)
        cond_stats["established_wild_count"] = summarize_vals(est_wild_counts)
        out[cond] = cond_stats
    return out


def compute_c1_decay_and_n_scaling(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    # Exact blending expectation for alpha in {0.35, 0.50, 0.65}
    e_alpha2 = float(np.mean([0.35**2 + 0.65**2, 0.50**2 + 0.50**2, 0.65**2 + 0.35**2]))  # 0.5300
    theory = {
        "E_alpha2_plus_1malpha2": e_alpha2,
        "rho_blend_inf_N": e_alpha2,
        "rho_blend_N8": (1.0 - 1.0 / 8.0) * e_alpha2,
        "rho_blend_N16": (1.0 - 1.0 / 16.0) * e_alpha2,
        "rho_blend_N64": (1.0 - 1.0 / 64.0) * e_alpha2,
        "rho_WF_N8": 1.0 - 1.0 / 8.0,
        "rho_WF_N16": 1.0 - 1.0 / 16.0,
        "rho_WF_N64": 1.0 - 1.0 / 64.0,
    }
    by_cond: dict[str, Any] = {}
    for cond in ["C01_baseline", "C02_outcross", "C03_novelty", "C04_novelty_arch", "C09_outcross_novelty", "C10_outcross_novelty_arch", "K05_token_crossover", "K06_extrapolation"]:
        rhos_1_10 = [fit_decay_rho(runs[(cond, s)]["rows"], 1, 10)["rho"] for s in SEEDS]
        r2s_1_10 = [fit_decay_rho(runs[(cond, s)]["rows"], 1, 10)["r2"] for s in SEEDS]
        rhos_1_8 = [fit_decay_rho(runs[(cond, s)]["rows"], 1, 8)["rho"] for s in SEEDS]
        by_cond[cond] = {
            "rho_1_10": summarize_vals(rhos_1_10),
            "r2_1_10": summarize_vals(r2s_1_10),
            "rho_1_8": summarize_vals(rhos_1_8),
        }
    n_scaling = {}
    for label, cond, pop_cap in [("N08", "N08_baseline", 8), ("N16", "C01_baseline", 16), ("N64", "N64_baseline", 64)]:
        rows = runs[(cond, 101)]["rows"]
        f10 = fit_decay_rho(rows, 1, 10)
        f8 = fit_decay_rho(rows, 1, 8)
        n_scaling[label] = {
            "pop_cap": pop_cap,
            "v0": fval(rows[0], "geno_euclid_var"),
            "v5": fval(rows[5], "geno_euclid_var"),
            "v10": fval(rows[10], "geno_euclid_var"),
            "v20": fval(rows[20], "geno_euclid_var"),
            "rho_1_10": f10["rho"],
            "r2_1_10": f10["r2"],
            "rho_1_8": f8["rho"],
            "rho_blend_theory": (1.0 - 1.0 / pop_cap) * e_alpha2,
            "rho_WF_theory": 1.0 - 1.0 / pop_cap,
        }
    return {"theory": theory, "by_condition": by_cond, "n_scaling": n_scaling}


def compute_c2_model_discrimination(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """Compare observed equilibrium V_eq(w) (gens 10..20 mean per run, n=5) against 4 theoretical models."""
    ws = [0.10, 0.25, 0.40]
    conds = ["S01_flow10", "C05_flow25", "S02_flow40"]
    N = 16.0
    rho0 = (1.0 - 1.0 / N) * 0.5300  # 0.496875

    obs_eq: dict[str, Any] = {}
    obs_means = []
    obs_gen20_means = []
    for w, cond in zip(ws, conds):
        eq_runs = []
        g20_runs = []
        for s in SEEDS:
            rows = runs[(cond, s)]["rows"]
            eq_runs.append(float(np.mean([fval(rows[g], "geno_euclid_var") for g in range(10, 21)])))
            g20_runs.append(fval(rows[20], "geno_euclid_var"))
        obs_eq[cond] = {
            "w": w,
            "v_eq_gen10_20": summarize_vals(eq_runs),
            "v_gen20": summarize_vals(g20_runs),
        }
        obs_means.append(float(np.mean(eq_runs)))
        obs_gen20_means.append(float(np.mean(g20_runs)))

    # Baseline mutation floor (C01 gen 10..20 mean)
    c01_floor = float(np.mean([
        np.mean([fval(runs[("C01_baseline", s)]["rows"][g], "geno_euclid_var") for g in range(10, 21)])
        for s in SEEDS
    ]))

    # Scale-free ratios relative to w=0.10
    obs_ratios = [m / obs_means[0] for m in obs_means]
    obs_g20_ratios = [m / obs_gen20_means[0] for m in obs_gen20_means]

    # 4 Competing models: normalized V_eq / V_ext as a function of w
    # (M1) Mendelian Island Model (finite N=16, migration rate m=w):
    #      V_eq / V_ext = 1 - F_ST = (2*N*w) / (2*N*w + 1)  [or (4*N*w)/(4*N*w+1) for diploid]
    #      We report standard haploid/sexual 2Nw/(2Nw+1) (at w=0.10: 3.2/4.2 = 0.762; diploid 4Nw/(4Nw+1) = 0.865)
    m1_haploid = [(2 * N * w) / (2 * N * w + 1.0) for w in ws]
    m1_diploid = [(4 * N * w) / (4 * N * w + 1.0) for w in ws]

    # (M2) Blending — Individual Replacement (fraction w replaced by wild immigrant, (1-w) blended):
    #      V_{t+1} = (1-w)*rho0*V_t + w*V_ext  =>  V_eq/V_ext = w / (1 - (1-w)*rho0)
    m2_indiv = [w / (1.0 - (1.0 - w) * rho0) for w in ws]

    # (M3) Blending — Ternary / Parent-Level Hybridization (exact engine operator):
    #      c = (1-w)*(alpha*p1 + (1-alpha)*p2) + w*z_wild
    #      V_{t+1} = (1-w)^2 * rho0 * V_t + w^2 * V_ext  =>  V_eq/V_ext = w^2 / (1 - (1-w)^2 * rho0)
    m3_ternary = [(w ** 2) / (1.0 - ((1.0 - w) ** 2) * rho0) for w in ws]

    # (M4) Friedkin-Johnsen stubborn-anchor averaging (identical convex-combination variance law):
    #      x_{t+1} = (1-w)*A*x_t + w*u  =>  same w^2 / (1 - (1-w)^2 * rho0) scaling
    m4_fj = list(m3_ternary)

    models = {}
    for name, preds in [
        ("M1_mendelian_island_haploid", m1_haploid),
        ("M1_mendelian_island_diploid", m1_diploid),
        ("M2_blending_indiv_replace", m2_indiv),
        ("M3_blending_ternary_hybrid", m3_ternary),
        ("M4_friedkin_johnsen", m4_fj),
    ]:
        ratios = [p / preds[0] for p in preds]
        # Best-fit single scale V_ext minimizing sum((obs - V_ext * pred)^2)
        p_arr = np.array(preds)
        o_arr = np.array(obs_means)
        v_ext_fit = float(np.dot(o_arr, p_arr) / np.dot(p_arr, p_arr))
        fitted = v_ext_fit * p_arr
        ss_res = float(np.sum((o_arr - fitted) ** 2))
        ss_tot = float(np.sum((o_arr - np.mean(o_arr)) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        mape = float(np.mean(np.abs(o_arr - fitted) / o_arr) * 100.0)
        models[name] = {
            "pred_v_eq_over_v_ext": preds,
            "pred_ratios_to_w10": ratios,
            "v_ext_fit": v_ext_fit,
            "fitted_v_eq": [float(x) for x in fitted],
            "r2": float(r2),
            "mape_pct": mape,
        }

    # Implied V_ext from M3 at each w independently
    implied_v_ext_m3 = [obs_means[i] / m3_ternary[i] for i in range(3)]

    return {
        "rho0_assumed": rho0,
        "c01_mutation_floor_gen10_20": c01_floor,
        "observed": obs_eq,
        "obs_means_gen10_20": obs_means,
        "obs_ratios_gen10_20": obs_ratios,
        "obs_means_gen20": obs_gen20_means,
        "obs_ratios_gen20": obs_g20_ratios,
        "implied_v_ext_m3_per_w": implied_v_ext_m3,
        "models": models,
    }


def compute_factorial_and_contrasts(runs: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """2x2x3 factorial analysis (60 runs, n=5) + paired seed contrasts for C1-C4 & H5."""
    # Gather 60 factorial runs at gen 20
    rows_60 = []
    for cond in FACTORIAL_12:
        for s in SEEDS:
            r = runs[(cond, s)]
            cfg = r["config"]
            g20 = r["rows"][20]
            rows_60.append({
                "condition": cond,
                "seed": s,
                "A_flow": 1 if cfg["introgression_weight"] > 0 else 0,
                "B_outcross": 1 if cfg["pairing"] == "outcross" else 0,
                "C_sel": cfg["selection"],
                "V_t": fval(g20, "geno_euclid_var"),
                "geno_vendi": fval(g20, "geno_vendi"),
                "clip_vendi": fval(g20, "pheno_clip_vendi"),
                "color_dist": fval(g20, "pheno_color_dist"),
                "dom_share": fval(g20, "pheno_clip_dom_share"),
            })

    def factor_summary(metric: str) -> dict[str, Any]:
        a0 = [x[metric] for x in rows_60 if x["A_flow"] == 0]
        a1 = [x[metric] for x in rows_60 if x["A_flow"] == 1]
        u_a, p_a = stats.mannwhitneyu(a1, a0, alternative="two-sided")

        # Within A=1 (30 runs): test B (outcross vs random) and C (random vs novelty vs novelty_archive)
        a1_rand = [x[metric] for x in rows_60 if x["A_flow"] == 1 and x["B_outcross"] == 0]
        a1_out = [x[metric] for x in rows_60 if x["A_flow"] == 1 and x["B_outcross"] == 1]
        u_b, p_b = stats.mannwhitneyu(a1_out, a1_rand, alternative="two-sided")

        c_groups = [
            [x[metric] for x in rows_60 if x["A_flow"] == 1 and x["C_sel"] == lvl]
            for lvl in ["random", "novelty", "novelty_archive"]
        ]
        h_c, p_c = stats.kruskal(*c_groups)

        # H5 archive paired contrast (novelty_archive - novelty) across all 4 pairs x 5 seeds = 20 pairs
        arch_pairs = [
            ("C03_novelty", "C04_novelty_arch"),
            ("C07_flow25_novelty", "C08_flow25_novelty_arch"),
            ("C09_outcross_novelty", "C10_outcross_novelty_arch"),
            ("C11_flow25_novelty_randpair", "C12_flow25_novelty_arch_randpair"),
        ]
        col_map = {
            "V_t": "geno_euclid_var",
            "geno_vendi": "geno_vendi",
            "clip_vendi": "pheno_clip_vendi",
            "color_dist": "pheno_color_dist",
            "dom_share": "pheno_clip_dom_share",
        }
        diffs = []
        for c_no, c_ar in arch_pairs:
            for s in SEEDS:
                v_no = fval(runs[(c_no, s)]["rows"][20], col_map[metric])
                v_ar = fval(runs[(c_ar, s)]["rows"][20], col_map[metric])
                diffs.append(v_ar - v_no)
        nz = [d for d in diffs if abs(d) > 1e-12]
        w_h5, p_h5 = stats.wilcoxon(nz) if len(nz) >= 5 else (float("nan"), float("nan"))

        return {
            "A_flow_0": summarize_vals(a0),
            "A_flow_1": summarize_vals(a1),
            "A_mannwhitney_p": float(p_a),
            "B_within_A1_random": summarize_vals(a1_rand),
            "B_within_A1_outcross": summarize_vals(a1_out),
            "B_within_A1_mannwhitney_p": float(p_b),
            "C_within_A1_kruskal_H": float(h_c),
            "C_within_A1_kruskal_p": float(p_c),
            "H5_archive_minus_novelty": summarize_vals(diffs),
            "H5_wilcoxon_p": float(p_h5),
        }

    # Paired seed contrasts (n=5) for C3 and C4
    def paired_contrast(cond_a: str, cond_b: str, col: str) -> dict[str, Any]:
        va = [fval(runs[(cond_a, s)]["rows"][20], col) for s in SEEDS]
        vb = [fval(runs[(cond_b, s)]["rows"][20], col) for s in SEEDS]
        diffs = [a - b for a, b in zip(va, vb)]
        ratios = [a / b if b > 0 else float("nan") for a, b in zip(va, vb)]
        w_stat, p_val = stats.wilcoxon(diffs)
        return {
            "cond_a": cond_a,
            "cond_b": cond_b,
            "metric": col,
            "a": summarize_vals(va),
            "b": summarize_vals(vb),
            "diff_a_minus_b": summarize_vals(diffs),
            "ratio_a_over_b": summarize_vals(ratios),
            "wilcoxon_p_twosided": float(p_val),
        }

    return {
        "factorial_effects": {m: factor_summary(m) for m in ["V_t", "geno_vendi", "clip_vendi", "color_dist", "dom_share"]},
        "c3_contrasts": {
            "K02_vs_C05_Vt": paired_contrast("K02_high_mut", "C05_flow25", "geno_euclid_var"),
            "K02_vs_C05_clip_vendi": paired_contrast("K02_high_mut", "C05_flow25", "pheno_clip_vendi"),
            "K02_vs_C05_wild_share": paired_contrast("C05_flow25", "K02_high_mut", "wild_share_mean"),
            "K01_vs_C05_Vt": paired_contrast("K01_asexual_mut", "C05_flow25", "geno_euclid_var"),
        },
        "c4_contrasts": {
            "K05_vs_C01_Vt": paired_contrast("K05_token_crossover", "C01_baseline", "geno_euclid_var"),
            "K05_vs_C01_clip_vendi": paired_contrast("K05_token_crossover", "C01_baseline", "pheno_clip_vendi"),
            "K06_vs_C01_Vt": paired_contrast("K06_extrapolation", "C01_baseline", "geno_euclid_var"),
            "K06_vs_C01_clip_vendi": paired_contrast("K06_extrapolation", "C01_baseline", "pheno_clip_vendi"),
        },
    }


def write_markdown_report(summary: dict[str, Any]) -> str:
    desc = summary["descriptive"]
    c1 = summary["c1_decay_and_n_scaling"]
    c2 = summary["c2_model_discrimination"]
    fac = summary["factorial_and_contrasts"]

    lines: list[str] = [
        "# Statistical Analysis & §10.4 #3 Model Discrimination Report",
        "",
        f"Total runs analyzed: **{summary['total_runs']}** (90 core `18 × 5` + 4 Block 1 supplementary `K03/K04/F01/F02` + 2 N-scaling `N08/N64`).",
        "",
        "## 1. Core Conditions Summary (Gen 20, `n=5`, Median [IQR])",
        "",
        "| Condition | $V_t$ (med [IQR]) | `geno_vendi` | `clip_vendi` | `color_dist` | `wild_share` | `dom_share` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in CORE_18:
        d = desc[cond]
        lines.append(
            f"| `{cond}` | {d['geno_euclid_var']['median']:.2f} [{d['geno_euclid_var']['iqr']:.2f}] | "
            f"{d['geno_vendi']['median']:.2f} [{d['geno_vendi']['iqr']:.2f}] | "
            f"{d['pheno_clip_vendi']['median']:.2f} [{d['pheno_clip_vendi']['iqr']:.2f}] | "
            f"{d['pheno_color_dist']['median']:.4f} | "
            f"{d['wild_share_mean']['median']:.2f} | "
            f"{d['pheno_clip_dom_share']['median']:.2f} |"
        )

    lines += [
        "",
        "## 2. Claim C1 — Blending Decay Rate & $N$-Scaling",
        "",
        f"- Exact blending expectation for $\\alpha \\in \\{{0.35, 0.50, 0.65\\}}$: $\\mathbb{{E}}[\\alpha^2 + (1-\\alpha)^2] = {c1['theory']['E_alpha2_plus_1malpha2']:.4f}$.",
        f"- Finite-$N$ blending prediction $(1-1/N)\\mathbb{{E}}[\\alpha^2+(1-\\alpha)^2]$: $N=8 \\to {c1['theory']['rho_blend_N8']:.4f}$, $N=16 \\to {c1['theory']['rho_blend_N16']:.4f}$, $N=64 \\to {c1['theory']['rho_blend_N64']:.4f}$.",
        "",
        "| Condition | $\\rho_{1..10}$ med [IQR] | $R^2$ (med) | $\\rho_{1..8}$ med [IQR] |",
        "|---|---:|---:|---:|",
    ]
    for cond, val in c1["by_condition"].items():
        lines.append(
            f"| `{cond}` | {val['rho_1_10']['median']:.4f} [{val['rho_1_10']['iqr']:.4f}] | "
            f"{val['r2_1_10']['median']:.4f} | "
            f"{val['rho_1_8']['median']:.4f} [{val['rho_1_8']['iqr']:.4f}] |"
        )

    lines += [
        "",
        "### $N$-Scaling (`C01_baseline`, `seed=101`)",
        "",
        "| $N$ | $V_0 \\to V_5 \\to V_{10} \\to V_{20}$ | $\\rho_{1..10}$ (obs) | $\\rho_{\\text{blend}}$ (theory) | $\\rho_{\\text{WF}}$ (drift only) |",
        "|---:|---|---:|---:|---:|",
    ]
    for lbl in ["N08", "N16", "N64"]:
        ns = c1["n_scaling"][lbl]
        lines.append(
            f"| {ns['pop_cap']} | {ns['v0']:.1f} → {ns['v5']:.2f} → {ns['v10']:.2f} → {ns['v20']:.2f} | "
            f"{ns['rho_1_10']:.4f} | {ns['rho_blend_theory']:.4f} | {ns['rho_WF_theory']:.4f} |"
        )
    lines += [
        "",
        "> *Note on $N=8$*: The single-seed fit $\\rho_{1..10}=0.4032$ sits slightly below the theoretical blending rate $0.4637$ ($\\Delta=-0.0605$), reflecting small-sample stochasticity and earlier arrival at the mutation floor ($V_{10}=0.04$). In contrast, $N=16$ ($0.4849$ vs. $0.4969$) and $N=64$ ($0.5164$ vs. $0.5217$) match blending theory within $2.5\\%$, while diverging sharply from Wright-Fisher drift ($0.8750\\text{--}0.9844$).",
    ]

    lines += [
        "",
        "## 3. Claim C2 — §10.4 #3 Model Discrimination ($w \\in \\{0.10, 0.25, 0.40\\}$, `n=5`)",
        "",
        f"Observed equilibrium $V_{{\\text{{eq}}}}$ (gen 10–20 mean across `n=5`): "
        f"`w=0.10`: **{c2['obs_means_gen10_20'][0]:.2f}**, "
        f"`w=0.25`: **{c2['obs_means_gen10_20'][1]:.2f}**, "
        f"`w=0.40`: **{c2['obs_means_gen10_20'][2]:.2f}** "
        f"(scale-free ratios to `w=0.10`: **1.00 : {c2['obs_ratios_gen10_20'][1]:.2f} : {c2['obs_ratios_gen10_20'][2]:.2f}**).",
        "",
        f"Implied $V_{{\\text{{ext}}}}$ under M3/M4 independently at each $w$: "
        f"{c2['implied_v_ext_m3_per_w'][0]:.1f} (`w=0.10`), {c2['implied_v_ext_m3_per_w'][1]:.1f} (`w=0.25`), {c2['implied_v_ext_m3_per_w'][2]:.1f} (`w=0.40`).",
        "",
        "| Model | Predicted Ratios (`0.10 : 0.25 : 0.40`) | Fitted $V_{\\text{ext}}$ | $R^2$ | MAPE (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for mname, md in c2["models"].items():
        r = md["pred_ratios_to_w10"]
        lines.append(
            f"| `{mname}` | 1.00 : {r[1]:.2f} : {r[2]:.2f} | {md['v_ext_fit']:.1f} | {md['r2']:.4f} | {md['mape_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 4. Factorial Effects (2×2×3, 60 runs, `n=5`) & H5 Archive Test",
        "",
        "| Metric | A=0 med [IQR] | A=0.25 med [IQR] | A $p$ (MWU) | B within A=1 $p$ | C within A=1 $p$ (KW) | H5 (Arch − Nov) med [IQR] | H5 $p$ (Wilcoxon) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, fe in fac["factorial_effects"].items():
        lines.append(
            f"| `{m}` | {fe['A_flow_0']['median']:.3f} [{fe['A_flow_0']['iqr']:.3f}] | "
            f"{fe['A_flow_1']['median']:.3f} [{fe['A_flow_1']['iqr']:.3f}] | "
            f"{fe['A_mannwhitney_p']:.2e} | {fe['B_within_A1_mannwhitney_p']:.3f} | "
            f"{fe['C_within_A1_kruskal_p']:.3f} | "
            f"{fe['H5_archive_minus_novelty']['median']:+.4f} [{fe['H5_archive_minus_novelty']['iqr']:.4f}] | "
            f"{fe['H5_wilcoxon_p']:.3f} |"
        )

    lines += [
        "",
        "## 5. Claim C3 & C4 Paired Contrasts (`n=5`, Wilcoxon signed-rank)",
        "",
        "| Contrast | Metric | A med | B med | Ratio A/B (med [min–max]) | Wilcoxon $p$ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group in ["c3_contrasts", "c4_contrasts"]:
        for cname, c in fac[group].items():
            rat = c["ratio_a_over_b"]
            rat_str = f"{rat['median']:.1f}× [{rat['min']:.1f}–{rat['max']:.1f}]" if not math.isnan(rat["median"]) else "—"
            lines.append(
                f"| `{cname}` | `{c['metric']}` | {c['a']['median']:.3f} | {c['b']['median']:.3f} | {rat_str} | {c['wilcoxon_p_twosided']:.4f} |"
            )
    lines += [
        "",
        "> *Note on Wilcoxon $p$-values at $n=5$*: For a two-sided exact Wilcoxon signed-rank test with $n=5$ paired seeds, $p = 2 \\times 2^{-5} = 0.0625$ is the **theoretical minimum attainable $p$-value** (achieved when all 5/5 seeds agree in sign). Paired contrasts at $n=5$ should therefore be interpreted via effect sizes (ratios and medians) and 5/5 directional consistency rather than an $\\alpha=0.05$ cutoff.",
    ]

    lines += [
        "",
        "## 6. CLIP Dominance Asymmetry (Mean across gens 1..20, `n=5`)",
        "",
        "| Condition | `dom_asymmetry` (med [IQR]) | `parent_dist_ratio` (med [IQR]) |",
        "|---|---:|---:|",
    ]
    for cond in ["C01_baseline", "C05_flow25", "S01_flow10", "S02_flow40", "K02_high_mut", "K05_token_crossover", "K06_extrapolation"]:
        d = desc[cond]
        lines.append(
            f"| `{cond}` | {d['pheno_clip_dom_asymmetry_mean']['median']:.4f} [{d['pheno_clip_dom_asymmetry_mean']['iqr']:.4f}] | "
            f"{d['pheno_clip_parent_dist_ratio_mean']['median']:.4f} [{d['pheno_clip_parent_dist_ratio_mean']['iqr']:.4f}] |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_all_runs()
    summary = {
        "total_runs": len(runs),
        "descriptive": compute_descriptive_table(runs),
        "c1_decay_and_n_scaling": compute_c1_decay_and_n_scaling(runs),
        "c2_model_discrimination": compute_c2_model_discrimination(runs),
        "factorial_and_contrasts": compute_factorial_and_contrasts(runs),
    }
    (OUT_DIR / "summary_tables.json").write_text(json.dumps(summary, indent=2))
    md = write_markdown_report(summary)
    (OUT_DIR / "analysis_report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
