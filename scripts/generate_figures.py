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
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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


def _load_sprite_rgb(path: Path, bg_rgb: tuple[int, int, int] = (245, 245, 248)) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (*bg_rgb, 255))
    return np.asarray(Image.alpha_composite(bg, img).convert("RGB"))


def make_fig0() -> None:
    """Fig 0 (Manuscript Fig 1): Conceptual diagram of frozen conditioning-space breeding."""
    sdir_c01 = RUNS_DIR / "block1" / "C01_baseline_seed101" / "sprites"
    sdir_c05 = RUNS_DIR / "block1" / "C05_flow25_seed101" / "sprites"
    has_sprites = sdir_c01.exists() and sdir_c05.exists()

    with mpl.rc_context(MPL_STYLE):
        fig, ax = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5.2)
        ax.axis("off")

        def add_box(x: float, y: float, w: float, h: float, title: str, subtitle: str = "",
                    fc: str = "#F7F9FC", ec: str = "#334155", lw: float = 1.1, ls: str = "-",
                    title_color: str = "#0F172A", title_y: float = 0.68) -> None:
            patch = FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
            )
            ax.add_patch(patch)
            if subtitle:
                ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                        fontsize=7.6, fontweight="bold", color=title_color, zorder=3)
                ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                        fontsize=6.5, color="#334155", zorder=3)
            else:
                ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                        fontsize=7.6, fontweight="bold", color=title_color, zorder=3)

        def add_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155",
                      lw: float = 1.2, rad: float = 0.0, ls: str = "-") -> None:
            arr = FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=5,head_width=3",
                color=color, linewidth=lw, linestyle=ls, zorder=4
            )
            ax.add_patch(arr)

        def place_sprite(path: Path, x: float, y: float, zoom: float = 0.82) -> None:
            if not path.exists():
                return
            arr = _load_sprite_rgb(path)
            # Upscale nearest-neighbor so PDF/PNG stays crisp
            pil = Image.fromarray(arr).resize((96, 96), Image.Resampling.NEAREST)
            oi = OffsetImage(np.asarray(pil), zoom=zoom * 0.28)
            ab = AnnotationBbox(oi, (x, y), frameon=True, pad=0.08,
                                bboxprops=dict(edgecolor="#CBD5E1", lw=0.6, facecolor="#F8FAFC"), zorder=5)
            ax.add_artist(ab)

        # Stage headers
        headers = [
            (1.05, 4.92, "1. Genotype Space"),
            (3.75, 4.92, "2. Recombination Operators"),
            (6.45, 4.92, "3. Frozen Generator"),
            (8.75, 4.92, "4. Phenotype & Loop"),
        ]
        for hx, hy, ht in headers:
            ax.text(hx, hy, ht, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B")

        # Column 1: Parents + Wild Pool
        add_box(0.10, 3.45, 1.98, 1.12, "", "", fc="#EFF6FF", ec=OI["blue"])
        ax.text(0.82, 4.26, "Parent 1 ($G_1$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=3)
        ax.text(0.82, 3.78, "voyage-4-nano\n$64\\times 2048$ tensor", ha="center", va="center", fontsize=6.2, color="#334155", zorder=3)

        add_box(0.10, 2.02, 1.98, 1.12, "", "", fc="#EFF6FF", ec=OI["blue"])
        ax.text(0.82, 2.83, "Parent 2 ($G_2$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=3)
        ax.text(0.82, 2.35, "voyage-4-nano\n$64\\times 2048$ tensor", ha="center", va="center", fontsize=6.2, color="#334155", zorder=3)

        add_box(0.10, 0.35, 1.98, 1.25, "External Wild Pool", "12 wild species ($G_{\\mathrm{wild}}$)\ninjected at weight $w$",
                fc="#ECFDF5", ec=OI["green"], ls="--", title_color="#065F46", title_y=0.74)

        # Column 2: Recombination operators
        add_box(2.50, 3.05, 2.55, 1.35, "Binary Lerp ($w=0$, C1)",
                r"$G_{\mathrm{pair}} = \alpha G_1 + (1-\alpha) G_2$" + "\n" + r"$\alpha \in \{0.35, 0.50, 0.65\}$ ($\beta=0.53$)",
                fc="#EFF6FF", ec=OI["blue"], title_color="#1E3A8A", title_y=0.76)
        add_box(2.50, 1.48, 2.55, 1.28, "", "", fc="#ECFDF5", ec=OI["green"])
        ax.text(3.775, 2.44, "Ternary Introgression ($w>0$, C2)", ha="center", va="center",
                fontsize=7.0, fontweight="bold", color="#065F46", zorder=3)
        ax.text(3.775, 1.85, r"$G_{\mathrm{child}} = (1-w)G_{\mathrm{pair}} + w G_{\mathrm{wild}}$" + "\n" + r"$w \in \{0.10, 0.25, 0.40\}$",
                ha="center", va="center", fontsize=6.4, color="#334155", zorder=3)

        add_box(2.50, 0.28, 2.55, 0.92, "Non-blending Control (C4)",
                "K05: slot-wise token crossover ($w=0$)\nK06: variance-preserving extrap.",
                fc="#FAF5FF", ec=OI["purple"], ls=":", title_color="#581C87", title_y=0.74)

        # Column 3: Frozen generator
        add_box(5.55, 1.80, 1.85, 2.05, "LiliPixel-V1-190M",
                "Flow-Matching DiT\n(191M params)\n\nWeights FROZEN\n(no retraining)",
                fc="#FFFBEB", ec=OI["orange"], lw=1.4, title_color="#92400E", title_y=0.80)

        # Column 4: Phenotype outputs
        sub_c01 = "" if has_sprites else "Gen-20 C01 sprites"
        sub_c05 = "" if has_sprites else "Gen-20 C05 sprites"
        add_box(7.85, 2.90, 2.02, 1.55, "Collapsed ($w=0$)", sub_c01,
                fc="#FEF2F2", ec=OI["vermilion"], title_color="#991B1B", title_y=0.86)
        add_box(7.85, 1.15, 2.02, 1.55, "Sustained ($w=0.25$)", sub_c05,
                fc="#ECFDF5", ec=OI["green"], title_color="#065F46", title_y=0.86)

        if has_sprites:
            # Redraw titles cleanly at top of Col 4 boxes + place sprites underneath with caption
            ax.text(8.86, 4.24, "Collapsed ($w=0$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#991B1B", zorder=4)
            ax.text(8.86, 3.06, "Gen-20 C01 (homogeneous)", ha="center", va="center", fontsize=6.1, color="#7F1D1D", zorder=4)
            ax.text(8.86, 2.49, "Sustained ($w=0.25$)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46", zorder=4)
            ax.text(8.86, 1.31, "Gen-20 C05 (wild-diverse)", ha="center", va="center", fontsize=6.1, color="#064E3B", zorder=4)
            # Clear auto-centered titles from empty-subtitle boxes
            for txt in list(ax.texts):
                if txt.get_text() in ("Collapsed ($w=0$)", "Sustained ($w=0.25$)") and txt.get_position()[1] < 4.0 and txt.get_position()[1] != 2.49:
                    txt.remove()
            place_sprite(sdir_c01 / "F1.png", 1.72, 4.01, zoom=0.72)
            place_sprite(sdir_c01 / "F3.png", 1.72, 2.58, zoom=0.72)
            place_sprite(sdir_c01 / "G20-01.png", 8.40, 3.64, zoom=0.80)
            place_sprite(sdir_c01 / "G20-02.png", 9.32, 3.64, zoom=0.80)
            place_sprite(sdir_c05 / "G20-01.png", 8.40, 1.89, zoom=0.80)
            place_sprite(sdir_c05 / "G20-05.png", 9.32, 1.89, zoom=0.80)

        # Arrows
        add_arrow(2.04, 4.00, 2.50, 3.85, color=OI["blue"])
        add_arrow(2.04, 2.60, 2.50, 3.45, color=OI["blue"])
        add_arrow(3.77, 3.00, 3.77, 2.81, color=OI["green"])
        add_arrow(2.04, 0.98, 2.50, 1.95, color=OI["green"], ls="--")
        add_arrow(5.04, 3.65, 5.50, 3.15, color=OI["blue"])
        add_arrow(5.04, 2.15, 5.50, 2.60, color=OI["green"])
        add_arrow(5.04, 0.75, 5.50, 2.15, color=OI["purple"], ls=":")
        add_arrow(7.44, 3.15, 7.80, 3.60, color=OI["vermilion"])
        add_arrow(7.44, 2.50, 7.80, 1.95, color=OI["green"])

        # Feedback loop arrow at bottom-right -> left
        add_arrow(8.86, 1.10, 1.06, 0.28, color="#475569", lw=1.1, rad=-0.10, ls="--")
        ax.text(5.3, 0.05, "Iterate selection & breeding over $t = 1 \\dots 20$ generations ($N=16$, no external objective)",
                ha="center", va="center", fontsize=6.8, style="italic", color="#475569")

        save_fig(fig, "fig0_concept_mechanism")


def make_fig5(strict: bool = False) -> bool:
    """Fig 5: Generation strip (Gen 0 / 5 / 10 / 20) comparing C01_baseline vs C05_flow25 (seed=101)."""
    sdir_c01 = RUNS_DIR / "block1" / "C01_baseline_seed101" / "sprites"
    sdir_c05 = RUNS_DIR / "block1" / "C05_flow25_seed101" / "sprites"
    if not (sdir_c01.exists() and sdir_c05.exists()):
        msg = "[SKIP Fig 5] Local gitignored runs/block1 sprites not found; pre-rendered Fig 5 is committed."
        if strict:
            raise FileNotFoundError(msg)
        print(msg)
        return False

    gens_show = [0, 5, 10, 20]
    m_c01 = list(csv.DictReader((RESULTS_DIR / "block1" / "C01_baseline_seed101" / "metrics.csv").open()))
    m_c05 = list(csv.DictReader((RESULTS_DIR / "block1" / "C05_flow25_seed101" / "metrics.csv").open()))

    def make_panel_tile(sdir: Path, gen: int) -> np.ndarray:
        pattern = "F*.png" if gen == 0 else f"G{gen}-*.png"
        pngs = sorted(sdir.glob(pattern))
        # 2x4 mosaic (gen 0 has 6 founders -> pad 2 white cells)
        rows, cols = 2, 4
        cell = 34
        canvas = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
        for idx, p in enumerate(pngs[: rows * cols]):
            r, c = divmod(idx, cols)
            sp = _load_sprite_rgb(p, bg_rgb=(245, 245, 248))
            canvas[r * cell + 1 : r * cell + 33, c * cell + 1 : c * cell + 33] = sp
        return canvas

    with mpl.rc_context(MPL_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.45), layout="constrained")
        conds = [
            ("C01 baseline ($w=0$)\nCollapse", sdir_c01, m_c01, OI["vermilion"]),
            ("C05 flow25 ($w=0.25$)\nSustained diversity", sdir_c05, m_c05, OI["green"]),
        ]
        for r_idx, (row_label, sdir, mrows, accent) in enumerate(conds):
            for c_idx, g in enumerate(gens_show):
                ax = axes[r_idx, c_idx]
                tile = make_panel_tile(sdir, g)
                ax.imshow(tile, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(accent if g == 20 else "#CBD5E1")
                    sp.set_linewidth(1.4 if g == 20 else 0.7)
                if r_idx == 0:
                    ax.set_title(f"Generation {g}", fontsize=8.5, fontweight="bold", pad=4)
                if c_idx == 0:
                    ax.set_ylabel(row_label, rotation=0, ha="right", va="center",
                                  fontsize=7.6, fontweight="bold", labelpad=8)
                vt = float(mrows[g]["geno_euclid_var"])
                cv = float(mrows[g]["pheno_clip_vendi"])
                ax.set_xlabel(f"$V_{{{g}}}={vt:.2f}$, CLIP={cv:.2f}", fontsize=6.8, labelpad=3)

        fig.suptitle("Population snapshots across generations (seed 101; Gen 0: 6 founders, Gen 5–20: first 8 of 16)",
                     fontsize=9.0, fontweight="bold")
        save_fig(fig, "fig5_generation_strip_c01_vs_c05")
    return True


def make_fig6() -> None:
    """Fig 6: Real pedigree DAG & ancestry composition from pedigree.json (C01 vs C05, seed=101)."""
    founder_ids = ["F1", "F2", "F3", "F4", "F5", "F6"]
    founder_labels = ["F1 Dragon", "F2 Slime", "F3 Fox", "F4 Owl", "F5 Mushroom", "F6 Chick"]
    founder_colors = [OI["green"], OI["blue"], OI["vermilion"], OI["sky"], OI["purple"], OI["orange"]]
    wild_color = "#111827"

    def parse_pedigree(cond_dir: str):
        recs = json.loads((RESULTS_DIR / "block1" / cond_dir / "pedigree.json").read_text())
        by_id = {r["id"]: r for r in recs}
        # Propagate ancestry vector: 6 founders + 1 wild bucket (index 6)
        anc: dict[str, np.ndarray] = {}
        for r in recs:
            rid = r["id"]
            if r["gen"] == 0:
                vec = np.zeros(7, dtype=float)
                vec[founder_ids.index(rid)] = 1.0
                anc[rid] = vec
            else:
                p1, p2 = r["parents"]
                alpha = float(r["alpha"])
                pair_vec = alpha * anc[p1] + (1.0 - alpha) * anc[p2]
                w = float(r["wild_weight"] or 0.0)
                if r["wild"] and w > 0:
                    vec = (1.0 - w) * pair_vec
                    vec[6] += w
                else:
                    vec = pair_vec
                anc[rid] = vec

        by_gen: dict[int, list[dict]] = {g: [] for g in range(21)}
        for r in recs:
            by_gen[int(r["gen"])].append(r)

        # Assign y-coordinates per gen sorted by dominant ancestry & wild share
        pos: dict[str, tuple[float, float]] = {}
        for g in range(21):
            lst = sorted(by_gen[g], key=lambda x: (int(np.argmax(anc[x["id"]])), -anc[x["id"]][6], x["id"]))
            n = len(lst)
            for idx, r in enumerate(lst):
                y = (idx + 0.5) / max(n, 1)
                pos[r["id"]] = (float(g), y)

        # Mean ancestry shares per generation (21 x 7)
        shares = np.zeros((21, 7), dtype=float)
        for g in range(21):
            vecs = np.array([anc[r["id"]] for r in by_gen[g]])
            shares[g] = vecs.mean(axis=0)
        return recs, by_id, anc, pos, shares

    c01_data = parse_pedigree("C01_baseline_seed101")
    c05_data = parse_pedigree("C05_flow25_seed101")
    gens = np.arange(21)

    with mpl.rc_context(MPL_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.4),
                                 gridspec_kw={"height_ratios": [1.55, 1.0]}, layout="constrained")

        panels = [
            (0, "A. C01 baseline ($w=0$) pedigree DAG", "C. C01 ancestry composition", c01_data),
            (1, "B. C05 flow25 ($w=0.25$) pedigree DAG", "D. C05 ancestry composition", c05_data),
        ]
        all_colors = founder_colors + [wild_color]
        all_labels = founder_labels + ["Wild pool (12 spp.)"]

        for col, title_top, title_bot, (recs, by_id, anc, pos, shares) in panels:
            ax_dag = axes[0, col]
            # Draw parent-offspring edges
            for r in recs:
                if r["gen"] == 0 or not r["parents"]:
                    continue
                x2, y2 = pos[r["id"]]
                for pid in r["parents"]:
                    x1, y1 = pos[pid]
                    ax_dag.plot([x1, x2], [y1, y2], color="#94A3B8", alpha=0.18, lw=0.45, zorder=1)
            # Draw nodes colored by dominant ancestry (founder or specific wild species in C05)
            wild_palette = plt.cm.tab20(np.linspace(0, 1, 12))
            wild_map: dict[str, int] = {}
            for r in recs:
                x, y = pos[r["id"]]
                v = anc[r["id"]]
                dom = int(np.argmax(v))
                sz = 26 if r["gen"] == 0 else 12
                if dom < 6:
                    c_node = all_colors[dom]
                    ec = "white"
                else:
                    wname = r.get("wild") or "wild"
                    if wname not in wild_map:
                        wild_map[wname] = len(wild_map) % 12
                    c_node = wild_palette[wild_map[wname]]
                    ec = "#111827"
                ax_dag.scatter(x, y, s=sz, color=c_node, edgecolors=ec, linewidths=0.4, zorder=3)

            ax_dag.set_xlim(-0.6, 20.6)
            ax_dag.set_ylim(-0.04, 1.04)
            ax_dag.set_xticks([0, 5, 10, 15, 20])
            ax_dag.set_yticks([])
            ax_dag.set_title(title_top, fontsize=8.5, fontweight="bold")
            if col == 0:
                ax_dag.set_ylabel("Individuals (sorted)", fontsize=8.0)

            # Bottom panel: stacked ancestry shares
            ax_st = axes[1, col]
            ax_st.stackplot(gens, shares.T, colors=all_colors, labels=all_labels, alpha=0.88, linewidth=0.2)
            ax_st.set_xlim(0, 20)
            ax_st.set_ylim(0, 1.0)
            ax_st.set_xticks([0, 5, 10, 15, 20])
            ax_st.set_yticks([0.0, 0.5, 1.0])
            ax_st.set_xlabel("Generation $t$")
            ax_st.set_title(title_bot, fontsize=8.2, fontweight="bold")
            if col == 0:
                ax_st.set_ylabel("Mean ancestry share")

        handles, labels = axes[1, 0].get_legend_handles_labels()
        try:
            fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7.0, frameon=False)
        except ValueError:
            # Compatibility fallback for matplotlib < 3.8
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=7.0, frameon=False)
        save_fig(fig, "fig6_pedigree_tree_c01_vs_c05")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate publication figures (Fig 0-6).")
    parser.add_argument("--skip-fig4", action="store_true", help="Skip sprite-dependent figures (Fig 4, Fig 5).")
    parser.add_argument("--strict-sprites", action="store_true", help="Fail if local runs/ sprites are missing.")
    args = parser.parse_args()

    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    if not args.skip_fig4:
        make_fig4(strict=args.strict_sprites)
        make_fig5(strict=args.strict_sprites)
    make_fig6()


if __name__ == "__main__":
    main()
