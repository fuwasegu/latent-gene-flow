#!/usr/bin/env python3
"""Calibrate variance-matched mutation sigma for H4 (review M-2).

Computes the expected per-child L2 displacement variance injected by three-way
introgression at weight w (relative to two-parent blending) on actual conditioning
features, and solves for the Gaussian mutation sigma (with mutation_rate=1.0)
that produces the exact same expected perturbation variance.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from latent_gene_flow.config import FOUNDER_SETS, WILD_POOL
from latent_gene_flow.genetics import blend_lerp
from latent_gene_flow.model import LiliPixelBackend, MockBackend


def calibrate_sigma(
    backend,
    founder_set: str = "pilot",
    w: float = 0.25,
    alphas: tuple[float, ...] = (0.35, 0.5, 0.65),
    suffix: str = ", transparent background",
) -> dict[str, float]:
    founders = [backend.encode_one(p + suffix) for _, p in FOUNDER_SETS[founder_set]]
    wilds = [backend.encode_one(p + suffix) for p in WILD_POOL]

    sq_diffs = []
    unit_noise_vars = []

    for i in range(len(founders)):
        for j in range(i + 1, len(founders)):
            fa, ma = founders[i]
            fb, mb = founders[j]
            for alpha in alphas:
                f2, m2 = blend_lerp(fa, ma, fb, mb, alpha)
                # Expected squared L2 norm of unit-sigma mutation: sigma^2 * f2.std()^2 * n_active * D
                n_active = int(m2.sum().item())
                dim = f2.shape[-1]
                unit_var = float((f2.std().item() ** 2) * n_active * dim)
                for fw, mw in wilds:
                    f3, m3 = blend_lerp(f2, m2, fw, mw, w)
                    # Displacement on active union tokens
                    diff = (f3 - f2)[m3]
                    sq_diffs.append(float((diff * diff).sum().item()))
                    unit_noise_vars.append(unit_var)

    mean_sq_diff = float(np.mean(sq_diffs))
    mean_unit_var = float(np.mean(unit_noise_vars))
    sigma_matched = float(np.sqrt(mean_sq_diff / mean_unit_var)) if mean_unit_var > 0 else 0.0
    return {
        "w": w,
        "mean_three_way_sq_displacement": mean_sq_diff,
        "mean_unit_mutation_sq_displacement": mean_unit_var,
        "sigma_matched": sigma_matched,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate variance-matched mutation sigma for H4.")
    p.add_argument("--w", type=float, default=0.25)
    p.add_argument("--founder-set", default="pilot", choices=sorted(FOUNDER_SETS))
    p.add_argument("--mock", action="store_true")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    backend = MockBackend() if args.mock else LiliPixelBackend(device=args.device)
    res = calibrate_sigma(backend, founder_set=args.founder_set, w=args.w)
    for k, v in res.items():
        print(f"{k}: {v:.6f}")


if __name__ == "__main__":
    main()
