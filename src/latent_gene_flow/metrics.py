"""Diversity metrics pipeline: genotype/phenotype cosine distance, Vendi Score, CLIP."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .genetics import ancestry_block_lengths
from .lineage import analyze_lineage


def _l2_normalize_rows(V: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return V / norms


def euclidean_variance_and_centroid_norm(V: np.ndarray) -> tuple[float, float]:
    """Compute within-generation Euclidean variance V_t and centroid norm R (§10.4).

    V_t = (1/n) sum_i ||v_i - mean(v)||^2, R = ||mean(v)||.
    """
    if len(V) == 0:
        return float("nan"), float("nan")
    X = np.asarray(V, dtype=np.float64)
    mu = X.mean(axis=0)
    R = float(np.linalg.norm(mu))
    V_t = float(np.mean(np.sum((X - mu) ** 2, axis=1)))
    return V_t, R


def mean_pairwise_cosine_distance(V: np.ndarray) -> float:
    """Mean pairwise cosine distance 1 - cos(u, v) over all i < j."""
    if len(V) < 2:
        return float("nan")
    U = _l2_normalize_rows(np.asarray(V, dtype=np.float64))
    sim = np.clip(U @ U.T, -1.0, 1.0)
    iu = np.triu_indices(len(U), 1)
    return float(1.0 - sim[iu].mean())


def vendi_score(V: np.ndarray, eps: float = 1e-12) -> float:
    """Vendi Score (Friedman & Dieng, 2022) with cosine similarity kernel K = U U^T."""
    n = len(V)
    if n == 0:
        return float("nan")
    if n == 1:
        return 1.0
    U = _l2_normalize_rows(np.asarray(V, dtype=np.float64))
    K = U @ U.T
    # Symmetrize for numerical stability and normalize by n
    K = 0.5 * (K + K.T) / n
    eigvals = np.linalg.eigvalsh(K)
    eigvals = eigvals[eigvals > eps]
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return float(np.exp(entropy))


def color_histogram_vec(path: str | Path, bins: int = 8) -> np.ndarray:
    """L2-normalized RGB color histogram (matches experiments/pilot/diversity.py)."""
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (70, 70, 70, 255))
    bg.alpha_composite(im)
    rgb = np.asarray(bg.convert("RGB"), dtype=np.float32)
    hist = []
    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=bins, range=(0, 256))
        hist.append(h)
    v = np.concatenate(hist).astype(np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class CLIPAnalyzer:
    """Optional CLIP image encoder & zero-shot classifier for phenotype diversity."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()

    def encode_images(self, paths: list[Path], batch_size: int = 32) -> np.ndarray:
        import torch

        vecs = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            imgs = []
            for p in batch_paths:
                im = Image.open(p).convert("RGBA")
                bg = Image.new("RGBA", im.size, (70, 70, 70, 255))
                bg.alpha_composite(im)
                imgs.append(bg.convert("RGB"))
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            with torch.no_grad():
                feats = self.model.get_image_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            vecs.append(feats.cpu().numpy())
        return np.concatenate(vecs, axis=0)

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        import torch

        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return feats.cpu().numpy()

    def zero_shot_classify(
        self,
        image_vecs: np.ndarray,
        labels: list[str],
    ) -> list[tuple[str, float]]:
        text_vecs = self.encode_texts([f"pixel art sprite of {lbl}" for lbl in labels])
        sims = image_vecs @ text_vecs.T
        out = []
        for row in sims:
            best_idx = int(np.argmax(row))
            out.append((labels[best_idx], float(row[best_idx])))
        return out


def evaluate_run(
    run_dir: str | Path,
    use_clip: bool = False,
    clip_analyzer: CLIPAnalyzer | None = None,
) -> dict[str, Any]:
    """Compute all per-generation and summary metrics for a completed run directory."""
    run_dir = Path(run_dir)
    pedigree = json.loads((run_dir / "pedigree.json").read_text(encoding="utf-8"))
    sprites_dir = run_dir / "sprites"
    features_path = run_dir / "pooled_features.npz"

    # 1. Lineage dynamics
    lineage_res = analyze_lineage(pedigree)
    rows_by_gen: dict[int, dict[str, Any]] = {
        row["gen"]: dict(row) for row in lineage_res["per_gen"]
    }

    # 2. Genotype diversity (from pooled_features.npz)
    if features_path.exists():
        data = np.load(features_path)
        gens_arr = data["gens"]
        vecs_arr = data["vectors"]
        has_raw = "raw_vectors" in data.files
        raw_arr = data["raw_vectors"] if has_raw else None
        for g in sorted(rows_by_gen):
            V = vecs_arr[gens_arr == g]
            rows_by_gen[g]["geno_cosine_dist"] = mean_pairwise_cosine_distance(V)
            rows_by_gen[g]["geno_vendi"] = vendi_score(V)
            vt_unit, r_unit = euclidean_variance_and_centroid_norm(V)
            rows_by_gen[g]["geno_unit_euclid_var"] = vt_unit
            rows_by_gen[g]["geno_unit_centroid_norm"] = r_unit
            if has_raw and raw_arr is not None:
                V_raw = raw_arr[gens_arr == g]
                vt_raw, r_raw = euclidean_variance_and_centroid_norm(V_raw)
                rows_by_gen[g]["geno_euclid_var"] = vt_raw
                rows_by_gen[g]["geno_centroid_norm"] = r_raw

    # 2b. Diploid / meiosis metrics (Issue #37, K07): haplotype pool variance,
    # heterozygosity, and ancestry block-length distribution.
    diploid_path = run_dir / "diploid_features.npz"
    diploid_summary: dict[str, Any] | None = None
    if diploid_path.exists():
        ddata = np.load(diploid_path)
        d_gens = ddata["gens"]
        hap_a_raw = ddata["hap_a_raw"]
        hap_b_raw = ddata["hap_b_raw"]
        het_dist = ddata["het_token_dist"]
        hap_a_orig = ddata["hap_a_origins"]
        hap_b_orig = ddata["hap_b_origins"]
        ratio_by_gen_diploid: dict[int, float] = {}
        for g in sorted(rows_by_gen):
            mg = d_gens == g
            if not np.any(mg):
                continue
            H_raw = np.concatenate([hap_a_raw[mg], hap_b_raw[mg]], axis=0)
            hap_v, hap_r = euclidean_variance_and_centroid_norm(H_raw)
            rows_by_gen[g]["hap_euclid_var"] = hap_v
            rows_by_gen[g]["hap_centroid_norm"] = hap_r
            expr_v = rows_by_gen[g].get("geno_euclid_var")
            if expr_v is not None and np.isfinite(hap_v) and hap_v > 0.0:
                ratio = float(expr_v / hap_v)
            else:
                ratio = float("nan")
            rows_by_gen[g]["expr_to_hap_var_ratio"] = ratio
            ratio_by_gen_diploid[int(g)] = ratio

            het_g = het_dist[mg]
            rows_by_gen[g]["heterozygosity_mean"] = float(np.mean(het_g))
            rows_by_gen[g]["heterozygosity_median"] = float(np.median(het_g))

            all_block_lens: list[int] = []
            n_blocks_list: list[int] = []
            for row_orig in np.concatenate([hap_a_orig[mg], hap_b_orig[mg]], axis=0):
                bl = ancestry_block_lengths(row_orig.tolist())
                all_block_lens.extend(bl)
                n_blocks_list.append(len(bl))
            if all_block_lens:
                arr_bl = np.asarray(all_block_lens, dtype=np.float64)
                rows_by_gen[g]["ancestry_block_len_median"] = float(np.median(arr_bl))
                rows_by_gen[g]["ancestry_block_len_mean"] = float(np.mean(arr_bl))
                rows_by_gen[g]["ancestry_block_len_iqr"] = float(
                    np.percentile(arr_bl, 75) - np.percentile(arr_bl, 25)
                )
                rows_by_gen[g]["ancestry_n_blocks_mean"] = float(np.mean(n_blocks_list))

        final_g_dip = max(rows_by_gen)
        fin_row = rows_by_gen[final_g_dip]
        diploid_summary = {
            "final_hap_euclid_var": fin_row.get("hap_euclid_var"),
            "final_expr_to_hap_var_ratio": fin_row.get("expr_to_hap_var_ratio"),
            "final_heterozygosity_mean": fin_row.get("heterozygosity_mean"),
            "final_heterozygosity_median": fin_row.get("heterozygosity_median"),
            "final_ancestry_block_len_median": fin_row.get("ancestry_block_len_median"),
            "final_ancestry_block_len_mean": fin_row.get("ancestry_block_len_mean"),
            "final_ancestry_block_len_iqr": fin_row.get("ancestry_block_len_iqr"),
            "final_ancestry_n_blocks_mean": fin_row.get("ancestry_n_blocks_mean"),
            "expr_to_hap_var_ratio_by_gen": ratio_by_gen_diploid,
        }

    # 3. Phenotype color histogram diversity
    gens_paths: dict[int, list[Path]] = {}
    for rec in pedigree:
        p = sprites_dir / f"{rec['id']}.png"
        if p.exists():
            gens_paths.setdefault(int(rec["gen"]), []).append(p)

    for g in sorted(rows_by_gen):
        paths = gens_paths.get(g, [])
        if paths:
            V = np.stack([color_histogram_vec(p) for p in paths])
            rows_by_gen[g]["pheno_color_dist"] = mean_pairwise_cosine_distance(V)
            rows_by_gen[g]["pheno_color_vendi"] = vendi_score(V)

    # 4. Optional CLIP phenotype diversity & per-generation zero-shot classification (review M-3)
    clip_zero_shot_by_gen: dict[int, dict[str, int]] | None = None
    final_zero_shot: dict[str, int] | None = None
    if use_clip:
        analyzer = clip_analyzer or CLIPAnalyzer()
        all_paths: list[Path] = []
        path_gens: list[int] = []
        path_ids: list[str] = []
        for rec in pedigree:
            p = sprites_dir / f"{rec['id']}.png"
            if p.exists():
                all_paths.append(p)
                path_gens.append(int(rec["gen"]))
                path_ids.append(rec["id"])
        if all_paths:
            clip_vecs = analyzer.encode_images(all_paths)
            path_gens_arr = np.array(path_gens)
            clip_by_id = {cid: clip_vecs[i] for i, cid in enumerate(path_ids)}

            # Phenotype dominance asymmetry in CLIP space (§10.4):
            # for sexual offspring with two parents in the run, compare d(child, P1) vs d(child, P2).
            asym_by_gen: dict[int, list[float]] = {}
            ratio_by_gen: dict[int, list[float]] = {}
            for rec in pedigree:
                parents = rec.get("parents") or []
                cid = rec["id"]
                if len(parents) == 2 and cid in clip_by_id and parents[0] in clip_by_id and parents[1] in clip_by_id:
                    vc = clip_by_id[cid]
                    d1 = max(0.0, float(1.0 - np.dot(vc, clip_by_id[parents[0]])))
                    d2 = max(0.0, float(1.0 - np.dot(vc, clip_by_id[parents[1]])))
                    g = int(rec["gen"])
                    if d1 + d2 > 1e-8:
                        asym_by_gen.setdefault(g, []).append(abs(d1 - d2) / (d1 + d2))
                    if d2 > 1e-8:
                        ratio_by_gen.setdefault(g, []).append(d1 / d2)

            cfg_path = run_dir / "config.json"
            labels: list[str] = []
            if cfg_path.exists():
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                founder_prompts = [
                    rec["prompt"] for rec in pedigree if rec["gen"] == 0 and rec.get("prompt")
                ]
                labels.extend(founder_prompts)
                labels.extend(cfg_data.get("wild_pool", []))

            all_preds = analyzer.zero_shot_classify(clip_vecs, labels) if labels else []
            if labels:
                clip_zero_shot_by_gen = {}

            for g in sorted(rows_by_gen):
                mask_g = path_gens_arr == g
                V = clip_vecs[mask_g]
                if len(V) > 0:
                    rows_by_gen[g]["pheno_clip_dist"] = mean_pairwise_cosine_distance(V)
                    rows_by_gen[g]["pheno_clip_vendi"] = vendi_score(V)
                    if g in asym_by_gen:
                        rows_by_gen[g]["pheno_clip_dom_asymmetry"] = float(np.mean(asym_by_gen[g]))
                    if g in ratio_by_gen:
                        rows_by_gen[g]["pheno_clip_parent_dist_ratio"] = float(np.median(ratio_by_gen[g]))
                    if labels and clip_zero_shot_by_gen is not None:
                        idxs = np.where(mask_g)[0]
                        counts: dict[str, int] = {}
                        for idx in idxs:
                            lbl, _ = all_preds[int(idx)]
                            counts[lbl] = counts.get(lbl, 0) + 1
                        sorted_counts = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
                        clip_zero_shot_by_gen[int(g)] = sorted_counts
                        total_g = len(idxs)
                        probs = [c / total_g for c in sorted_counts.values()]
                        dom_morph, dom_count = next(iter(sorted_counts.items()))
                        rows_by_gen[g]["pheno_clip_dom_morph"] = dom_morph
                        rows_by_gen[g]["pheno_clip_dom_share"] = dom_count / total_g
                        rows_by_gen[g]["pheno_clip_morph_hhi"] = sum(p * p for p in probs)
                        rows_by_gen[g]["pheno_clip_morph_entropy"] = -sum(
                            p * float(np.log(p)) for p in probs if p > 0
                        )

            if clip_zero_shot_by_gen:
                final_g = max(clip_zero_shot_by_gen)
                final_zero_shot = clip_zero_shot_by_gen[final_g]

    # Write per-generation metrics.csv using the union of keys across all rows (review L-6)
    ordered_rows = [rows_by_gen[g] for g in sorted(rows_by_gen)]
    csv_path = run_dir / "metrics.csv"
    if ordered_rows:
        fieldnames: list[str] = []
        seen: set[str] = set()
        for row in ordered_rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(ordered_rows)

    summary = {
        "run_dir": str(run_dir),
        "n_generations": max(rows_by_gen) if rows_by_gen else 0,
        "gen0": ordered_rows[0] if ordered_rows else None,
        "final": ordered_rows[-1] if ordered_rows else None,
        "founder_extinction_gen": lineage_res["founder_extinction_gen"],
        "final_shares": lineage_res["final_shares"],
        "established_wild_species": lineage_res["established_wild_species"],
        "final_clip_zero_shot": final_zero_shot,
        "clip_zero_shot_by_gen": clip_zero_shot_by_gen,
        "diploid_summary": diploid_summary,
    }
    (run_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
