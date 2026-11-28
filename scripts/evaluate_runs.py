#!/usr/bin/env python3
"""Evaluate one or more completed run directories and aggregate metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from latent_gene_flow.metrics import CLIPAnalyzer, evaluate_run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate latent-gene-flow run directories.")
    p.add_argument("paths", type=Path, nargs="+", help="Run directories or parent folder containing runs.")
    p.add_argument("--clip", action="store_true", help="Compute CLIP Vendi Score and zero-shot labels.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--aggregate-csv", type=Path, default=None, help="Optional combined CSV across all runs.")
    return p.parse_args()


def discover_run_dirs(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if (p / "pedigree.json").exists():
            found.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child / "pedigree.json").exists():
                    found.append(child)
    return found


def main() -> None:
    args = parse_args()
    run_dirs = discover_run_dirs(args.paths)
    if not run_dirs:
        print("No run directories with pedigree.json found.", file=sys.stderr)
        sys.exit(1)

    clip_analyzer = CLIPAnalyzer(device=args.device) if args.clip else None
    all_rows: list[dict] = []

    for rdir in run_dirs:
        summary = evaluate_run(rdir, use_clip=args.clip, clip_analyzer=clip_analyzer)
        cfg_path = rdir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        name = cfg.get("name", rdir.name)
        seed = cfg.get("seed", "")
        final = summary.get("final") or {}
        print(
            f"{rdir.name:30s} | gen={summary['n_generations']:2d} | "
            f"geno_dist={final.get('geno_cosine_dist', float('nan')):.4f} | "
            f"geno_vendi={final.get('geno_vendi', float('nan')):.2f} | "
            f"color_dist={final.get('pheno_color_dist', float('nan')):.4f} | "
            f"founders_alive={final.get('founder_alive', 0)} | "
            f"dom_share={final.get('dominant_lineage_share', float('nan')):.3f}"
        )
        with (rdir / "metrics.csv").open("r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                row["condition"] = name
                row["seed"] = seed
                row["run_dir"] = rdir.name
                all_rows.append(row)

    if args.aggregate_csv and all_rows:
        args.aggregate_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["condition", "seed", "run_dir"] + [
            k for k in all_rows[0].keys() if k not in ("condition", "seed", "run_dir")
        ]
        with args.aggregate_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nWrote aggregated metrics to {args.aggregate_csv}")


if __name__ == "__main__":
    main()
