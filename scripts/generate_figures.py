#!/usr/bin/env python3
"""Generate publication-ready figures (PDF + 300 DPI PNG) for latent-gene-flow.

Follows .agent/skills/scientific-visualization/SKILL.md:
  - Okabe-Ito colorblind-safe palette + redundant markers/linestyles
  - Matplotlib OO API with layout="constrained"
  - Explicit n=5 uncertainty (median + IQR bands, raw seed points)
  - Nearest-neighbor upscaling for 32x32 pixel-art sprites (no interpolation blur)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = REPO_ROOT / "runs"
FIG_DIR = REPO_ROOT / "docs" / "figures"

SEEDS = [101, 102, 103, 104, 105]

# Okabe-Ito colorblind-safe palette (on white background)
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#777777",
}

MPL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def load_series(cond: str, col: str, seeds: list[int] = SEEDS, subdir: str | None = None) -> np.ndarray:
    """Return array of shape (len(seeds), 21) for metric `col` across generations 0..20."""
    mat = []
    for s in seeds:
        if subdir is not None:
            p = RESULTS_DIR / subdir / f"{cond}_seed{s}" / "metrics.csv"
        else:
            b = s - 100
            p = RESULTS_DIR / f"block{b}" / f"{cond}_seed{s}" / "metrics.csv"
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        mat.append([float(r[col]) for r in rows])
    return np.array(mat, dtype=float)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.[pdf|png]")


def make_fig1() -> None:
    """Fig 1: Claim C1 — Blending collapse trajectories (n=5) & N-scaling invariance."""
    gens = np.arange(21)
    with mpl.rc_context(MPL_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")

        # Panel A: V_t trajectories (n=5, median + IQR)
        specs = [
            ("K05_token_crossover", "K05 token crossover ($w=0$)", OI["green"], "-", "s"),
            ("K06_extrapolation", "K06 extrapolation ($w=0$)", OI["purple"], "--", "^"),
            ("C01_baseline", "C01 lerp baseline ($w=0$)", OI["blue"], "-", "o"),
            ("C02_outcross", "C02 lerp + outcross ($w=0$)", OI["vermilion"], "-.", "D"),
        ]
        for cond, label, color, ls, mk in specs:
            arr = load_series(cond, "geno_euclid_var")
            med = np.median(arr, axis=0)
            q25, q75 = np.percentile(arr, [25, 75], axis=0)
            ax1.plot(gens, med, color=color, ls=ls, marker=mk, markersize=3.2, markevery=2, label=label)
            ax1.fill_between(gens, q25, q75, color=color, alpha=0.16, linewidth=0)

        # Theoretical reference lines starting from V_0
        v0 = float(np.median(load_series("C01_baseline", "geno_euclid_var")[:, 0]))
        t_ref = np.arange(0, 12)
        ax1.plot(t_ref, v0 * (0.4969 ** t_ref), color=OI["black"], ls=":", lw=1.1, label=r"Blending theory ($\rho=0.497$)")
        ax1.plot(gens, v0 * ((15 / 16) ** gens), color=OI["gray"], ls=":", lw=1.1, label=r"WF drift only ($\rho=0.938$)")

        ax1.set_yscale("log")
        ax1.set_ylim(0.01, 1000)
        ax1.set_xlim(0, 20)
        ax1.set_xticks([0, 5, 10, 15, 20])
        ax1.set_xlabel("Generation $t$")
        ax1.set_ylabel(r"Genotype Euclidean variance $V_t$ (log)")
        ax1.set_title("A. Blending vs. non-blending ($n=5$)")
        ax1.grid(True, which="major", alpha=0.22, lw=0.5)
        ax1.legend(loc="lower left", ncol=1, handlelength=2.2)

        # Panel B: N-scaling (N=8, 16, 64, seed=101)
        n_specs = [
            ("N08_baseline", "n_scaling", r"$N=8$ ($\rho_{1..10}=0.403$)", OI["orange"], "--", "^"),
            ("C01_baseline", None, r"$N=16$ ($\rho_{1..10}=0.485$)", OI["blue"], "-", "o"),
            ("N64_baseline", "n_scaling", r"$N=64$ ($\rho_{1..10}=0.516$)", OI["vermilion"], "-.", "s"),
        ]
        for cond, sub, label, color, ls, mk in n_specs:
            arr = load_series(cond, "geno_euclid_var", seeds=[101], subdir=sub)[0]
            ax2.plot(gens, arr, color=color, ls=ls, marker=mk, markersize=3.5, markevery=2, label=label)

        ax2.plot(gens, v0 * ((63 / 64) ** gens), color=OI["gray"], ls=":", lw=1.2, label=r"WF drift $N=64$ ($\rho=0.984$)")
        ax2.plot(t_ref, v0 * (0.5217 ** t_ref), color=OI["black"], ls=":", lw=1.1, label=r"Blending $N=64$ ($\rho=0.522$)")

        ax2.set_yscale("log")
        ax2.set_ylim(0.01, 1000)
        ax2.set_xlim(0, 20)
        ax2.set_xticks([0, 5, 10, 15, 20])
        ax2.set_xlabel("Generation $t$")
        ax2.set_ylabel(r"Genotype Euclidean variance $V_t$ (log)")
        ax2.set_title(r"B. $N$-invariance of collapse (seed 101)")
        ax2.grid(True, which="major", alpha=0.22, lw=0.5)
        ax2.legend(loc="lower left", handlelength=2.2)

        save_fig(fig, "fig1_blending_collapse_and_n_scaling")


def make_fig2() -> None:
    """Fig 2: Claim C2 — Dose-response trajectories & §10.4 #3 model discrimination."""
    gens = np.arange(21)
    summary = json.loads((RESULTS_DIR / "analysis" / "summary_tables.json").read_text())
    c2 = summary["c2_model_discrimination"]

    with mpl.rc_context(MPL_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")

        # Panel A: V_t trajectories across w
        w_specs = [
            ("S02_flow40", r"$w=0.40$ (S02)", OI["vermilion"], "-", "D"),
            ("C05_flow25", r"$w=0.25$ (C05)", OI["green"], "-", "s"),
            ("S01_flow10", r"$w=0.10$ (S01)", OI["sky"], "--", "^"),
            ("C01_baseline", r"$w=0.00$ (C01)", OI["blue"], ":", "o"),
        ]
        for cond, label, color, ls, mk in w_specs:
            arr = load_series(cond, "geno_euclid_var")
            med = np.median(arr, axis=0)
            q25, q75 = np.percentile(arr, [25, 75], axis=0)
            ax1.plot(gens, med, color=color, ls=ls, marker=mk, markersize=3.2, markevery=2, label=label)
            ax1.fill_between(gens, q25, q75, color=color, alpha=0.18, linewidth=0)

        ax1.axvspan(10, 20, color=OI["gray"], alpha=0.08, label="Equilibrium window ($t=10$–$20$)")
        ax1.set_yscale("log")
        ax1.set_ylim(0.01, 500)
        ax1.set_xlim(0, 20)
        ax1.set_xticks([0, 5, 10, 15, 20])
        ax1.set_xlabel("Generation $t$")
        ax1.set_ylabel(r"Genotype Euclidean variance $V_t$ (log)")
        ax1.set_title("A. Gene-flow equilibrium trajectories ($n=5$)")
        ax1.grid(True, which="major", alpha=0.22, lw=0.5)
        ax1.legend(loc="lower left", handlelength=2.1)

        # Panel B: Model discrimination (scale-free ratio V_eq(w) / V_eq(0.10))
        w_grid = np.linspace(0.08, 0.42, 200)
        rho0 = c2["rho0_assumed"]
        N = 16.0

        def m1_fn(w):
            return (2 * N * w) / (2 * N * w + 1.0)

        def m2_fn(w):
            return w / (1.0 - (1.0 - w) * rho0)

        def m3_fn(w):
            return (w ** 2) / (1.0 - ((1.0 - w) ** 2) * rho0)

        ax2.plot(w_grid, m3_fn(w_grid) / m3_fn(0.10), color=OI["green"], ls="-", lw=2.0,
                 label=r"M3/M4: Ternary blend / FJ ($R^2=1.000$, MAPE 0.4%)")
        ax2.plot(w_grid, m2_fn(w_grid) / m2_fn(0.10), color=OI["orange"], ls="--", lw=1.6,
                 label=r"M2: Indiv. replacement ($R^2=0.815$, MAPE 85%)")
        ax2.plot(w_grid, m1_fn(w_grid) / m1_fn(0.10), color=OI["vermilion"], ls=":", lw=1.6,
                 label=r"M1: Mendelian island ($R^2=0.196$, MAPE 171%)")

        # Observed per-seed ratios normalized by mean(w=0.10)
        ws = [0.10, 0.25, 0.40]
        obs_means = c2["obs_means_gen10_20"]
        base_m = obs_means[0]
        for w, cond in zip(ws, ["S01_flow10", "C05_flow25", "S02_flow40"]):
            arr = load_series(cond, "geno_euclid_var")[:, 10:21].mean(axis=1) / base_m
            ax2.scatter([w] * len(arr), arr, color=OI["black"], s=14, alpha=0.55, zorder=5)
        ax2.plot(ws, [m / base_m for m in obs_means], "o", color=OI["black"], markersize=5.5,
                 markerfacecolor="white", markeredgewidth=1.5, zorder=6, label="Observed mean ($n=5$, gen 10–20)")

        ax2.set_xlim(0.07, 0.43)
        ax2.set_ylim(0, 13.5)
        ax2.set_xticks(ws)
        ax2.set_xlabel("External introgression weight $w$")
        ax2.set_ylabel(r"Normalized equilibrium $V_{\mathrm{eq}}(w) / V_{\mathrm{eq}}(0.10)$")
        ax2.set_title("B. Model discrimination (§10.4 #3)")
        ax2.grid(True, which="major", alpha=0.22, lw=0.5)
        ax2.legend(loc="upper left", fontsize=6.7, handlelength=2.0)

        save_fig(fig, "fig2_model_discrimination_c2")


def make_fig3() -> None:
    """Fig 3: Full condition comparison (C1-C4 & Factorial) — genotype V_t vs phenotype diversity/dominance."""
    with mpl.rc_context(MPL_STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")

        # Panel A: Gen-20 V_t across key conditions (raw n=5 points + median bar)
        groups = [
            ("C01_baseline", "C01\nw=0", OI["blue"]),
            ("C03_novelty", "C03\nnov", OI["blue"]),
            ("C04_novelty_arch", "C04\narch", OI["blue"]),
            ("S01_flow10", "S01\nw=.10", OI["sky"]),
            ("C05_flow25", "C05\nw=.25", OI["green"]),
            ("C08_flow25_novelty_arch", "C08\nfull", OI["green"]),
            ("S02_flow40", "S02\nw=.40", OI["green"]),
            ("K02_high_mut", "K02\nmut", OI["orange"]),
            ("K05_token_crossover", "K05\ntok", OI["purple"]),
            ("K06_extrapolation", "K06\next", OI["vermilion"]),
        ]
        xs = np.arange(len(groups))
        rng = np.random.default_rng(42)
        for i, (cond, _, color) in enumerate(groups):
            vals = load_series(cond, "geno_euclid_var")[:, 20]
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax1.scatter(i + jitter, vals, color=color, s=18, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=4)
            med = float(np.median(vals))
            ax1.hlines(med, i - 0.28, i + 0.28, color=OI["black"], lw=1.6, zorder=5)

        ax1.set_yscale("log")
        ax1.set_ylim(0.008, 1000)
        ax1.set_xticks(xs)
        ax1.set_xticklabels([g[1] for g in groups], fontsize=6.5)
        ax1.set_ylabel(r"Gen-20 genotype variance $V_{20}$ (log)")
        ax1.set_title("A. Gen-20 genotype variance ($n=5$, bar=med)")
        ax1.grid(True, axis="y", alpha=0.22, lw=0.5)
        ax1.annotate("K01 asexual mut\n($V_{20}\\approx 9.1\\times 10^4$, off-scale)",
                     xy=(7, 700), xytext=(4.3, 450), fontsize=6.5, color=OI["gray"],
                     ha="center")

        # Panel B: Phenotype CLIP Vendi vs Dominant Morph Share (Gen 20, n=5 medians + IQR errorbars)
        scatter_specs = [
            ("C01_baseline", "C01 (w=0)", OI["blue"], "o"),
            ("C02_outcross", "C02 (outcross)", OI["blue"], "D"),
            ("C03_novelty", "C03 (nov)", OI["sky"], "^"),
            ("C05_flow25", "C05 (w=0.25)", OI["green"], "s"),
            ("C08_flow25_novelty_arch", "C08 (full)", OI["green"], "P"),
            ("S01_flow10", "S01 (w=0.10)", OI["sky"], "v"),
            ("S02_flow40", "S02 (w=0.40)", OI["green"], "*"),
            ("K02_high_mut", "K02 (high mut)", OI["orange"], "X"),
            ("K01_asexual_mut", "K01 (off-manifold)", OI["gray"], "x"),
            ("K05_token_crossover", "K05 (tok cross)", OI["purple"], "s"),
            ("K06_extrapolation", "K06 (extrap)", OI["vermilion"], "^"),
        ]
        for cond, label, color, mk in scatter_specs:
            cv = load_series(cond, "pheno_clip_vendi")[:, 20]
            ds = load_series(cond, "pheno_clip_dom_share")[:, 20]
            x_med, x_q25, x_q75 = np.percentile(ds, [50, 25, 75])
            y_med, y_q25, y_q75 = np.percentile(cv, [50, 25, 75])
            ax2.errorbar(
                x_med, y_med,
                xerr=[[x_med - x_q25], [x_q75 - x_med]],
                yerr=[[y_med - y_q25], [y_q75 - y_med]],
                fmt=mk, color=color, markersize=5.5, elinewidth=0.9, capsize=2, label=label,
            )

        ax2.set_xlim(0.08, 1.0)
        ax2.set_ylim(1.10, 2.38)
        ax2.set_xlabel("Dominant morph share at Gen 20 (lower = less collapse)")
        ax2.set_ylabel("Phenotype CLIP Vendi Score at Gen 20")
        ax2.set_title("B. Phenotype diversity vs. dominance ($n=5$)")
        ax2.grid(True, alpha=0.22, lw=0.5)
        ax2.legend(loc="upper right", fontsize=6.2, ncol=2, columnspacing=0.8, handletextpad=0.3)

        save_fig(fig, "fig3_factorial_and_c3_c4")


def make_fig4(strict: bool = False) -> bool:
    """Fig 4: Qualitative sprite gallery (Gen 20, seed=101) across key conditions.

    Requires local `runs/block1/*/sprites/` (gitignored binary artifacts).
    On a fresh clone where `runs/` is absent, skips cleanly with an explicit notice
    unless `strict=True` is requested.
    """
    rows_spec = [
        ("Founders (Gen 0)", RUNS_DIR / "block1" / "C01_baseline_seed101" / "sprites", 0, 6),
        ("C01 baseline (w=0)", RUNS_DIR / "block1" / "C01_baseline_seed101" / "sprites", 20, 8),
        ("C05 flow25 (w=0.25)", RUNS_DIR / "block1" / "C05_flow25_seed101" / "sprites", 20, 8),
        ("K02 high mut (σ*=1.40)", RUNS_DIR / "block1" / "K02_high_mut_seed101" / "sprites", 20, 8),
        ("K01 asexual mut", RUNS_DIR / "block1" / "K01_asexual_mut_seed101" / "sprites", 20, 8),
        ("K05 token crossover", RUNS_DIR / "block1" / "K05_token_crossover_seed101" / "sprites", 20, 8),
        ("K06 extrapolation", RUNS_DIR / "block1" / "K06_extrapolation_seed101" / "sprites", 20, 8),
    ]
    missing = [str(sdir) for _, sdir, _, _ in rows_spec if not sdir.exists()]
    if missing:
        msg = (
            "[SKIP Fig 4] Local gitignored sprite directories not found "
            f"({len(missing)}/{len(rows_spec)} missing, e.g. {missing[0]}). "
            "Pre-rendered docs/figures/fig4_qualitative_sprites_grid.[pdf|png] is committed; "
            "re-run after generating local runs/block1 sprites to rebuild Fig 4."
        )
        if strict:
            raise FileNotFoundError(msg)
        print(msg)
        return False

    n_rows = len(rows_spec)
    n_cols = 8

    with mpl.rc_context(MPL_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.8, 5.2), layout="constrained")
        for r_idx, (label, sdir, gen, count) in enumerate(rows_spec):
            pattern = "F*.png" if gen == 0 else f"G{gen}-*.png"
            pngs = sorted(sdir.glob(pattern))[:count]
            assert len(pngs) == count, f"Expected {count} sprites matching {pattern} in {sdir}, got {len(pngs)}"
            for c_idx in range(n_cols):
                ax = axes[r_idx, c_idx]
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if c_idx < len(pngs):
                    img = Image.open(pngs[c_idx]).convert("RGBA")
                    bg = Image.new("RGBA", img.size, (245, 245, 248, 255))
                    comp = Image.alpha_composite(bg, img).convert("RGB")
                    ax.imshow(comp, interpolation="nearest")
                else:
                    ax.set_facecolor("white")
                if c_idx == 0:
                    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=6, fontweight="bold")

        fig.suptitle("Qualitative Gen-20 phenotypes across conditions (seed 101, first 8 individuals)", fontsize=9.5, fontweight="bold")
        save_fig(fig, "fig4_qualitative_sprites_grid")
    return True


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate publication figures (Fig 1-4).")
    parser.add_argument("--skip-fig4", action="store_true", help="Skip Fig 4 sprite montage.")
    parser.add_argument("--strict-sprites", action="store_true", help="Fail if local runs/ sprites for Fig 4 are missing.")
    args = parser.parse_args()

    make_fig1()
    make_fig2()
    make_fig3()
    if not args.skip_fig4:
        make_fig4(strict=args.strict_sprites)


if __name__ == "__main__":
    main()
