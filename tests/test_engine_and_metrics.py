"""Unit and integration tests for latent_gene_flow engine, genetics, lineage, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from latent_gene_flow.config import ExperimentConfig
from latent_gene_flow.engine import BreedingEngine
from latent_gene_flow.genetics import blend, blend_lerp, blend_slerp, mutate, pooled
from latent_gene_flow.lineage import analyze_lineage, compute_ancestry
from latent_gene_flow.metrics import evaluate_run, mean_pairwise_cosine_distance, vendi_score
from latent_gene_flow.model import MockBackend
from latent_gene_flow.suites import build_config, build_suite


def test_blend_lerp_and_slerp():
    torch.manual_seed(0)
    fa = torch.randn(8, 16)
    fb = torch.randn(8, 16)
    ma = torch.tensor([True, True, True, True, False, False, False, False])
    mb = torch.tensor([True, True, False, False, True, True, False, False])

    # Lerp boundaries and disjoint masks
    f0, m0 = blend_lerp(fa, ma, fb, mb, 0.0)
    assert torch.equal(m0, ma | mb)
    assert torch.allclose(f0[:4], fa[:4])
    assert torch.allclose(f0[4:6], fb[4:6])

    f1, _ = blend_lerp(fa, ma, fb, mb, 1.0)
    assert torch.allclose(f1[:2], fb[:2])
    assert torch.allclose(f1[2:4], fa[2:4])

    # Slerp preserves norm when norms are equal and handles collinear vectors safely
    ua = fa / fa.norm(dim=-1, keepdim=True)
    ub = fb / fb.norm(dim=-1, keepdim=True)
    fs, ms = blend_slerp(ua, ma, ub, mb, 0.5)
    assert torch.equal(ms, ma | mb)
    assert torch.allclose(fs[:2].norm(dim=-1), torch.ones(2), atol=1e-4)

    # Collinear fallback should not produce NaNs
    fc, _ = blend(ua, ma, ua, mb, 0.5, method="slerp")
    assert not torch.isnan(fc).any()


def test_vendi_and_cosine_distance():
    # Identical vectors -> distance 0, Vendi Score 1
    V_same = np.ones((5, 8), dtype=np.float64)
    assert abs(mean_pairwise_cosine_distance(V_same)) < 1e-12
    assert abs(vendi_score(V_same) - 1.0) < 1e-9

    # Orthogonal unit vectors -> distance 1, Vendi Score == n
    V_orth = np.eye(4, dtype=np.float64)
    assert abs(mean_pairwise_cosine_distance(V_orth) - 1.0) < 1e-12
    assert abs(vendi_score(V_orth) - 4.0) < 1e-9


def test_ancestry_and_lineage():
    pedigree = [
        {"id": "F1", "gen": 0, "parents": None, "alpha": None, "wild": None, "wild_weight": None},
        {"id": "F2", "gen": 0, "parents": None, "alpha": None, "wild": None, "wild_weight": None},
        {"id": "G1-01", "gen": 1, "parents": ["F1", "F2"], "alpha": 0.5, "wild": "octopus monster", "wild_weight": 0.25},
        {"id": "G2-01", "gen": 2, "parents": ["G1-01", "F1"], "alpha": 0.5, "wild": None, "wild_weight": None},
    ]
    anc = compute_ancestry(pedigree)
    # G1-01: 0.75 * (0.5 F1 + 0.5 F2) + 0.25 WILD:octopus monster
    assert abs(anc["G1-01"]["F1"] - 0.375) < 1e-6
    assert abs(anc["G1-01"]["F2"] - 0.375) < 1e-6
    assert abs(anc["G1-01"]["WILD:octopus monster"] - 0.25) < 1e-6
    assert abs(sum(anc["G2-01"].values()) - 1.0) < 1e-6

    lin = analyze_lineage(pedigree)
    assert lin["founder_extinction_gen"]["F1"] is None
    assert "octopus monster" in lin["established_wild_species"]


def test_checkpoint_resume_exact_reproducibility(tmp_path: Path):
    backend = MockBackend()
    cfg_full = build_config("C08_flow25_novelty_arch", seed=42, n_gen=4, pop_cap=8)
    full_dir = tmp_path / "full"
    BreedingEngine(cfg_full, backend, full_dir).run(verbose=False)

    # Run 2 generations, then resume to 4 generations
    resumed_dir = tmp_path / "resumed"
    cfg_part = build_config("C08_flow25_novelty_arch", seed=42, n_gen=2, pop_cap=8)
    BreedingEngine(cfg_part, backend, resumed_dir).run(verbose=False)
    BreedingEngine(cfg_full, backend, resumed_dir).run(verbose=False)

    ped_full = json.loads((full_dir / "pedigree.json").read_text())
    ped_res = json.loads((resumed_dir / "pedigree.json").read_text())
    assert ped_full == ped_res

    f_full = np.load(full_dir / "pooled_features.npz")["vectors"]
    f_res = np.load(resumed_dir / "pooled_features.npz")["vectors"]
    assert np.allclose(f_full, f_res, atol=1e-6)


def test_all_condition_types_and_metrics(tmp_path: Path):
    backend = MockBackend()
    for cond in [
        "C01_baseline",
        "C02_outcross",
        "C03_novelty",
        "C04_novelty_arch",
        "C05_flow25",
        "C07_flow25_novelty",
        "C08_flow25_novelty_arch",
        "K01_asexual_mut",
        "K02_high_mut",
        "K03_slerp_baseline",
        "F01_alt_baseline",
    ]:
        cfg = build_config(cond, seed=101, n_gen=4, pop_cap=8)
        rdir = tmp_path / cond
        summary = BreedingEngine(cfg, backend, rdir).run(verbose=False)
        assert summary["n_gen"] == 4
        assert (rdir / "chart.png").exists()
        assert (rdir / "metrics.csv").exists() is False  # not yet evaluated
        msum = evaluate_run(rdir, use_clip=False)
        assert (rdir / "metrics.csv").exists()
        assert msum["final"]["geno_vendi"] >= 1.0
        assert msum["final"]["pheno_color_vendi"] >= 1.0


def test_review_fixes_factorial_extinction_and_pop_trajectory(tmp_path: Path):
    # H-1: full 2x2x3 factorial has all 12 distinct (A, B, C) combinations and is seed-blocked
    cfgs = build_suite("factorial_full", seeds=[101, 102])
    assert len(cfgs) == 24
    combos = {
        (c.introgression_weight, c.pairing, c.selection)
        for c in cfgs[:12]
    }
    assert len(combos) == 12
    assert all(c.seed == 101 for c in cfgs[:12])
    assert all(c.seed == 102 for c in cfgs[12:])

    # L-2: A=0 and A=0.25 share exact same population-size trajectory (no odd double-introgression)
    backend = MockBackend()
    s0 = BreedingEngine(build_config("C01_baseline", seed=101, n_gen=4, pop_cap=16), backend, tmp_path / "a0").run(verbose=False)
    s25 = BreedingEngine(build_config("C05_flow25", seed=101, n_gen=4, pop_cap=16), backend, tmp_path / "a25").run(verbose=False)
    assert s0["n_individuals"] == s25["n_individuals"]

    # L-5: permanent extinction checks last present gen (not first gap)
    ped = [
        {"id": "F1", "gen": 0, "parents": None, "alpha": None, "wild": None, "wild_weight": None},
        {"id": "F2", "gen": 0, "parents": None, "alpha": None, "wild": None, "wild_weight": None},
        {"id": "G1-01", "gen": 1, "parents": ["F1", "F1"], "alpha": 0.5, "wild": None, "wild_weight": None},
        {"id": "G2-01", "gen": 2, "parents": ["F1", "F2"], "alpha": 0.5, "wild": None, "wild_weight": None},
        {"id": "G3-01", "gen": 3, "parents": ["G1-01", "G1-01"], "alpha": 0.5, "wild": None, "wild_weight": None},
    ]
    lin = analyze_lineage(ped)
    assert lin["founder_extinction_gen"]["F1"] is None
    assert lin["founder_extinction_gen"]["F2"] == 3  # absent in gen 1, returned in gen 2, extinct in gen 3


def test_k05_k06_and_euclidean_variance(tmp_path: Path):
    backend = MockBackend()
    for cond in ["K05_token_crossover", "K06_extrapolation"]:
        cfg = build_config(cond, seed=101, n_gen=6, pop_cap=16)
        rdir = tmp_path / cond
        BreedingEngine(cfg, backend, rdir).run(verbose=False)
        msum = evaluate_run(rdir, use_clip=False)
        fin = msum["final"]
        assert "geno_euclid_var" in fin and fin["geno_euclid_var"] > 0.0
        assert "geno_centroid_norm" in fin and fin["geno_centroid_norm"] > 0.0
        assert "geno_unit_euclid_var" in fin
        # Particulate / extrapolative crossover should resist rapid collapse vs C01
        assert fin["geno_cosine_dist"] > 0.05


