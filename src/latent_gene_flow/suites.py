"""Predefined experiment condition registry for the factorial study (H1-H5)."""

from __future__ import annotations

from dataclasses import replace

from .config import ExperimentConfig

# Common defaults matching Section 4.2 of docs/research-plan.md
BASE_DEFAULTS = dict(
    founder_set="pilot",
    pop_cap=16,
    n_gen=20,
    blend_alphas=[0.35, 0.5, 0.65],
    min_per_pair=1,
    mutation_mode="probabilistic",
    mutation_rate=0.10,
    mutation_sigma=0.15,
    interpolation="lerp",
    reproduction="sexual",
)

CONDITIONS: dict[str, dict] = {
    # --- Core factorial conditions (H1, H2, H3, H5) ---
    "C01_baseline": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
    },
    "C02_outcross": {
        "introgression_weight": 0.0,
        "pairing": "outcross",
        "selection": "random",
    },
    "C03_novelty": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "novelty",
    },
    "C04_novelty_arch": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "novelty_archive",
    },
    "C05_flow25": {
        "introgression_weight": 0.25,
        "pairing": "random",
        "selection": "random",
    },
    "C06_flow25_outcross": {
        "introgression_weight": 0.25,
        "pairing": "outcross",
        "selection": "random",
    },
    "C07_flow25_novelty": {
        "introgression_weight": 0.25,
        "pairing": "outcross",
        "selection": "novelty",
    },
    "C08_flow25_novelty_arch": {
        "introgression_weight": 0.25,
        "pairing": "outcross",
        "selection": "novelty_archive",
    },
    # --- Remaining 4 cells to complete the full 2x2x3 (A x B x C) factorial ---
    "C09_outcross_novelty": {
        "introgression_weight": 0.0,
        "pairing": "outcross",
        "selection": "novelty",
    },
    "C10_outcross_novelty_arch": {
        "introgression_weight": 0.0,
        "pairing": "outcross",
        "selection": "novelty_archive",
    },
    "C11_flow25_novelty_randpair": {
        "introgression_weight": 0.25,
        "pairing": "random",
        "selection": "novelty",
    },
    "C12_flow25_novelty_arch_randpair": {
        "introgression_weight": 0.25,
        "pairing": "random",
        "selection": "novelty_archive",
    },
    # --- Gene flow rate sweep (H2) ---
    "S01_flow10": {
        "introgression_weight": 0.10,
        "pairing": "random",
        "selection": "random",
    },
    "S02_flow40": {
        "introgression_weight": 0.40,
        "pairing": "random",
        "selection": "random",
    },
    # --- Controls (H4 mutation vs introgression, and Lerp vs Slerp) ---
    # Mutation sigma for K01/K02 is the variance-matched sigma* = 1.4023 for
    # introgression w=0.25, calibrated on real voyage-4-nano embeddings with
    # scripts/calibrate_mutation_sigma.py (Colab L4 smoke run, 2026-11-28;
    # sigma_calibration.json). Both H4 arms use the same matched variance.
    "K01_asexual_mut": {
        "reproduction": "asexual",
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "mutation_rate": 1.0,
        "mutation_sigma": 1.4023,
    },
    "K02_high_mut": {
        # Variance-matched to three-way cross (w=0.25) on MongoDB/voyage-4-nano@587d8d6d:
        # mean_three_way_sq=2716.15, mean_unit_mut_sq=1381.28 -> sigma*=1.4023 (review M-2)
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "mutation_rate": 1.0,
        "mutation_sigma": 1.4023,
    },
    "K03_slerp_baseline": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "interpolation": "slerp",
    },
    "K04_slerp_flow25": {
        "introgression_weight": 0.25,
        "pairing": "random",
        "selection": "random",
        "interpolation": "slerp",
    },
    # --- Particulate & variance-preserving crossover controls (§10.4, Claim C4) ---
    "K05_token_crossover": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "interpolation": "token_crossover",
    },
    "K06_extrapolation": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "interpolation": "extrapolation",
    },
    # --- Diploid meiosis controls (Issue #37, follow-up study) ---
    "K07_meiosis": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "interpolation": "meiosis",
        "meiosis_recomb_lambda": 1.0,
    },
    "K07_meiosis_norecomb": {
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
        "interpolation": "meiosis",
        "meiosis_recomb_lambda": 0.0,
    },
    # --- Alternative founder set (founder dependence check) ---
    "F01_alt_baseline": {
        "founder_set": "alt",
        "introgression_weight": 0.0,
        "pairing": "random",
        "selection": "random",
    },
    "F02_alt_flow25_novelty_arch": {
        "founder_set": "alt",
        "introgression_weight": 0.25,
        "pairing": "outcross",
        "selection": "novelty_archive",
    },
}

SUITES: dict[str, list[str]] = {
    "smoke": ["C01_baseline", "C07_flow25_novelty"],
    "priority": [
        "C01_baseline",
        "C02_outcross",
        "C03_novelty",
        "C04_novelty_arch",
        "C05_flow25",
        "C06_flow25_outcross",
        "C07_flow25_novelty",
        "C08_flow25_novelty_arch",
    ],
    "factorial_full": [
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
    ],
    "sweep": ["S01_flow10", "S02_flow40"],
    "controls": [
        "K01_asexual_mut",
        "K02_high_mut",
        "K03_slerp_baseline",
        "K04_slerp_flow25",
        "K05_token_crossover",
        "K06_extrapolation",
        "F01_alt_baseline",
        "F02_alt_flow25_novelty_arch",
    ],
    "c4_controls": ["K05_token_crossover", "K06_extrapolation"],
    "k07_meiosis": ["K07_meiosis", "K07_meiosis_norecomb"],
    "all": list(CONDITIONS.keys()),
}


def build_config(condition: str, seed: int = 101, **overrides) -> ExperimentConfig:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}. Available: {sorted(CONDITIONS)}")
    params = {**BASE_DEFAULTS, **CONDITIONS[condition], **overrides}
    cfg = ExperimentConfig(name=condition, seed=seed, **params)
    cfg.validate()
    return cfg


def build_suite(
    suite_name: str,
    seeds: list[int] | None = None,
    block_by_seed: bool = True,
    **overrides,
) -> list[ExperimentConfig]:
    """Build a list of ExperimentConfigs for a suite.

    When block_by_seed=True (default, following experimental-design blocking),
    schedules all conditions for seed 1, then all conditions for seed 2, etc.,
    so even a partially completed multi-session run yields balanced replicate blocks.
    """
    if suite_name not in SUITES:
        raise ValueError(f"Unknown suite {suite_name!r}. Available: {sorted(SUITES)}")
    if seeds is None:
        seeds = [101] if suite_name == "smoke" else [101, 102, 103, 104, 105]
    configs = []
    conds = SUITES[suite_name]
    pairs = (
        [(cond, s) for s in seeds for cond in conds]
        if block_by_seed
        else [(cond, s) for cond in conds for s in seeds]
    )
    for cond, s in pairs:
        extra = dict(overrides)
        if suite_name == "smoke":
            extra.setdefault("n_gen", 5)
            extra.setdefault("pop_cap", 8)
        configs.append(build_config(cond, seed=s, **extra))
    return configs
