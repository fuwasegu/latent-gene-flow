"""Lineage dynamics, ancestry propagation, extinction, and founder-effect metrics."""

from __future__ import annotations

import math
from typing import Any


def compute_ancestry(pedigree: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Propagate exact founder + wild ancestry fractions across the pedigree."""
    ancestry: dict[str, dict[str, float]] = {}

    for rec in pedigree:
        cid = rec["id"]
        parents = rec.get("parents")
        if not parents:
            anc: dict[str, float] = {cid: 1.0}
        elif len(parents) == 1:
            anc = dict(ancestry.get(parents[0], {parents[0]: 1.0}))
        else:
            pa, pb = parents[0], parents[1]
            alpha = float(rec.get("alpha") if rec.get("alpha") is not None else 0.5)
            anc_a = ancestry.get(pa, {pa: 1.0})
            anc_b = ancestry.get(pb, {pb: 1.0})
            anc = {}
            for k, v in anc_a.items():
                anc[k] = anc.get(k, 0.0) + (1.0 - alpha) * v
            for k, v in anc_b.items():
                anc[k] = anc.get(k, 0.0) + alpha * v

        wild = rec.get("wild")
        if wild:
            w = float(rec.get("wild_weight") if rec.get("wild_weight") is not None else 0.25)
            anc = {k: (1.0 - w) * v for k, v in anc.items()}
            wkey = f"WILD:{wild}"
            anc[wkey] = anc.get(wkey, 0.0) + w

        # Drop negligible floating-point dust and normalize to sum=1
        anc = {k: v for k, v in anc.items() if v > 1e-9}
        total = sum(anc.values())
        if total > 0:
            anc = {k: v / total for k, v in anc.items()}
        ancestry[cid] = anc

    return ancestry


def _entropy_and_hhi(shares: dict[str, float]) -> tuple[float, float, float]:
    vals = [v for v in shares.values() if v > 0.0]
    if not vals:
        return 0.0, 0.0, 0.0
    total = sum(vals)
    probs = [v / total for v in vals]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    hhi = sum(p * p for p in probs)
    max_share = max(probs)
    return entropy, hhi, max_share


def analyze_lineage(pedigree: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-generation and run-level lineage dynamics from a pedigree."""
    ancestry = compute_ancestry(pedigree)
    founders = [rec["id"] for rec in pedigree if int(rec["gen"]) == 0]

    gens: dict[int, list[str]] = {}
    for rec in pedigree:
        gens.setdefault(int(rec["gen"]), []).append(rec["id"])

    sorted_gens = sorted(gens)
    per_gen: list[dict[str, Any]] = []
    founder_presence: dict[str, list[int]] = {f: [] for f in founders}
    wild_presence: dict[str, list[int]] = {}

    for g in sorted_gens:
        ids = gens[g]
        n = len(ids)
        mean_shares: dict[str, float] = {}
        dominant_counts: dict[str, int] = {}
        for cid in ids:
            anc = ancestry[cid]
            for k, v in anc.items():
                mean_shares[k] = mean_shares.get(k, 0.0) + v / n
            if anc:
                dom = max(anc.items(), key=lambda kv: kv[1])[0]
                dominant_counts[dom] = dominant_counts.get(dom, 0) + 1

        founder_shares = {f: mean_shares.get(f, 0.0) for f in founders}
        wild_shares = {k: v for k, v in mean_shares.items() if k.startswith("WILD:")}

        for f in founders:
            if founder_shares[f] > 1e-6:
                founder_presence[f].append(g)
        for wk, wv in wild_shares.items():
            if wv > 1e-6:
                wild_presence.setdefault(wk, []).append(g)

        all_ent, all_hhi, max_share = _entropy_and_hhi(mean_shares)
        f_ent, _, _ = _entropy_and_hhi(founder_shares)
        dom_lineage = max(mean_shares.items(), key=lambda kv: kv[1])[0] if mean_shares else None
        dom_by_count = (
            max(dominant_counts.items(), key=lambda kv: kv[1])[0] if dominant_counts else None
        )
        dom_by_count_frac = (
            dominant_counts[dom_by_count] / n if dom_by_count and n > 0 else 0.0
        )

        per_gen.append(
            {
                "gen": g,
                "n": n,
                "founder_alive": sum(1 for v in founder_shares.values() if v > 1e-6),
                "founder_effective_n": math.exp(f_ent) if any(founder_shares.values()) else 0.0,
                "wild_share_mean": sum(wild_shares.values()),
                "wild_species_present": len(wild_shares),
                "lineage_entropy": all_ent,
                "lineage_effective_n": math.exp(all_ent) if mean_shares else 0.0,
                "lineage_hhi": all_hhi,
                "dominant_lineage": dom_lineage,
                "dominant_lineage_share": max_share,
                "dominant_count_lineage": dom_by_count,
                "dominant_count_frac": dom_by_count_frac,
            }
        )

    # Founder extinction generation: first generation after which the founder
    # never reappears (i.e. permanent extinction; review L-5).
    founder_extinction: dict[str, int | None] = {}
    for f in founders:
        present = founder_presence[f]
        if not present:
            founder_extinction[f] = sorted_gens[0] if sorted_gens else 0
        elif present[-1] == sorted_gens[-1]:
            founder_extinction[f] = None
        else:
            last_idx = sorted_gens.index(present[-1])
            founder_extinction[f] = sorted_gens[last_idx + 1]

    final_g = sorted_gens[-1] if sorted_gens else 0
    final_ids = gens.get(final_g, [])
    final_shares: dict[str, float] = {}
    if final_ids:
        for cid in final_ids:
            for k, v in ancestry[cid].items():
                final_shares[k] = final_shares.get(k, 0.0) + v / len(final_ids)

    established_wild = sorted(
        k[5:]
        for k, v in final_shares.items()
        if k.startswith("WILD:") and v >= 0.05
    )

    return {
        "per_gen": per_gen,
        "founder_extinction_gen": founder_extinction,
        "final_shares": final_shares,
        "established_wild_species": established_wild,
    }
