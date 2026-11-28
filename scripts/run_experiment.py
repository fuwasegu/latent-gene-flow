#!/usr/bin/env python3
"""CLI entrypoint to run one or more breeding experiments with checkpointing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow running directly from repo root without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from latent_gene_flow.config import ExperimentConfig
from latent_gene_flow.engine import BreedingEngine
from latent_gene_flow.metrics import CLIPAnalyzer, evaluate_run
from latent_gene_flow.model import LiliPixelBackend, MockBackend
from latent_gene_flow.suites import CONDITIONS, SUITES, build_config, build_suite


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run latent-gene-flow breeding experiments.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="Path to a YAML/JSON ExperimentConfig file.")
    group.add_argument("--condition", choices=sorted(CONDITIONS), help="Named condition preset.")
    group.add_argument("--suite", choices=sorted(SUITES), help="Named suite of conditions.")

    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds to run.")
    p.add_argument("--out-root", type=Path, default=Path("runs"), help="Root output directory.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--mock", action="store_true", help="Use fast MockBackend (no GPU/download).")
    p.add_argument("--n-gen", type=int, default=None, help="Override n_gen.")
    p.add_argument("--pop-cap", type=int, default=None, help="Override pop_cap.")
    p.add_argument("--batch-size", type=int, default=None, help="Override diffusion batch_size.")
    p.add_argument("--eval", action="store_true", help="Compute metrics after each run.")
    p.add_argument("--clip", action="store_true", help="Include CLIP metrics during --eval.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.n_gen is not None:
        overrides["n_gen"] = args.n_gen
    if args.pop_cap is not None:
        overrides["pop_cap"] = args.pop_cap
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size

    configs: list[ExperimentConfig] = []
    if args.config is not None:
        cfg = ExperimentConfig.load(args.config)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if args.seeds:
            for s in args.seeds:
                d = cfg.to_dict()
                d["seed"] = s
                configs.append(ExperimentConfig.from_dict(d))
        else:
            configs.append(cfg)
    elif args.condition is not None:
        seeds = args.seeds or [101]
        for s in seeds:
            configs.append(build_config(args.condition, seed=s, **overrides))
    else:
        configs = build_suite(args.suite, seeds=args.seeds, **overrides)

    # Load model backend ONCE and reuse across all conditions/seeds in this session
    sample_cfg = configs[0]
    if args.mock:
        backend = MockBackend(image_size=sample_cfg.image_size, device="cpu")
        print("Using MockBackend (CPU)", flush=True)
    else:
        backend = LiliPixelBackend(
            model_id=sample_cfg.model_id,
            model_revision=sample_cfg.model_revision,
            text_encoder_id=sample_cfg.text_encoder_id,
            text_encoder_revision=sample_cfg.text_encoder_revision,
            device=args.device,
            image_size=sample_cfg.image_size,
            steps=sample_cfg.steps,
            guidance=sample_cfg.guidance,
            batch_size=sample_cfg.batch_size,
        )
        print(f"Loaded LiliPixelBackend on {backend.device}", flush=True)

    clip_analyzer = CLIPAnalyzer(device=args.device) if (args.eval and args.clip) else None

    for idx, cfg in enumerate(configs, 1):
        run_dir = args.out_root / f"{cfg.name}_seed{cfg.seed}"
        print(f"\n=== [{idx}/{len(configs)}] {cfg.name} (seed={cfg.seed}) -> {run_dir} ===", flush=True)
        engine = BreedingEngine(cfg, backend, run_dir)
        summary = engine.run(verbose=True)
        print(f"Finished: {summary}", flush=True)
        if args.eval:
            msum = evaluate_run(run_dir, use_clip=args.clip, clip_analyzer=clip_analyzer)
            final = msum.get("final") or {}
            print(
                f"Metrics (gen {msum['n_generations']}): "
                f"geno_dist={final.get('geno_cosine_dist', float('nan')):.4f} "
                f"geno_vendi={final.get('geno_vendi', float('nan')):.2f} "
                f"color_dist={final.get('pheno_color_dist', float('nan')):.4f} "
                f"dom_share={final.get('dominant_lineage_share', float('nan')):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
