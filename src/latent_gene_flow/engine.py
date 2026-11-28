"""Unified multi-generational breeding engine with checkpoint/resume support."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from .chart import render_family_chart
from .config import ExperimentConfig
from .genetics import blend, mutate, pooled, pooled_raw
from .model import GenerativeBackend


class BreedingEngine:
    """Runs a single multi-generational breeding experiment with full checkpointing."""

    def __init__(
        self,
        config: ExperimentConfig,
        backend: GenerativeBackend,
        out_dir: str | Path,
    ) -> None:
        config.validate()
        self.cfg = config
        self.backend = backend
        self.device = backend.device
        self.out_dir = Path(out_dir)
        self.sprites_dir = self.out_dir / "sprites"
        self.state_path = self.out_dir / "state.pt"
        self.pedigree_path = self.out_dir / "pedigree.json"
        self.features_path = self.out_dir / "pooled_features.npz"

        self.rng = random.Random(config.seed)
        self.seed_counter = config.seed * 10000
        self.wild_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.individuals: dict[str, dict[str, Any]] = {}
        self.pedigree: list[dict[str, Any]] = []
        self.archive_vecs: list[torch.Tensor] = []  # pooled vectors from past generations

    def _next_seed(self) -> int:
        self.seed_counter += 1
        return self.seed_counter

    def _wild_feats(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        if name not in self.wild_cache:
            self.wild_cache[name] = self.backend.encode_one(name + self.cfg.suffix)
        return self.wild_cache[name]

    def _save_state(self, current: list[str]) -> None:
        cpu_inds = {}
        for cid, ind in self.individuals.items():
            cpu_inds[cid] = {
                "feats": ind["feats"].detach().cpu(),
                "mask": ind["mask"].detach().cpu(),
                "gen": ind["gen"],
                "parents": ind["parents"],
                "alpha": ind["alpha"],
                "mutated": ind["mutated"],
                "mutation_seed": ind.get("mutation_seed"),
                "wild": ind.get("wild"),
                "wild_weight": ind.get("wild_weight"),
                "prompt": ind.get("prompt"),
                "gen_seed": ind.get("gen_seed"),
            }
        state = {
            "config": self.cfg.to_dict(),
            "individuals": cpu_inds,
            "pedigree": self.pedigree,
            "current": current,
            "seed_counter": self.seed_counter,
            "rng_state": self.rng.getstate(),
            "archive_vecs": [v.detach().cpu() for v in self.archive_vecs],
        }
        tmp_path = self.state_path.with_suffix(".pt.tmp")
        torch.save(state, tmp_path)
        tmp_path.replace(self.state_path)

        # Also persist human-readable pedigree & pooled genotype matrix incrementally
        self.pedigree_path.write_text(
            json.dumps(self.pedigree, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if self.cfg.save_features:
            ids = [rec["id"] for rec in self.pedigree]
            raw_vecs = np.stack(
                [
                    pooled_raw(self.individuals[cid]["feats"], self.individuals[cid]["mask"])
                    .detach()
                    .cpu()
                    .numpy()
                    for cid in ids
                ]
            )
            norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
            vecs = raw_vecs / np.where(norms > 0, norms, 1.0)
            np.savez_compressed(
                self.features_path,
                ids=np.array(ids),
                gens=np.array([rec["gen"] for rec in self.pedigree], dtype=np.int32),
                vectors=vecs.astype(np.float32),
                raw_vectors=raw_vecs.astype(np.float32),
            )

    def _load_state(self) -> list[str]:
        st = torch.load(self.state_path, map_location="cpu", weights_only=False)
        self.individuals.clear()
        for cid, ind in st["individuals"].items():
            ind["feats"] = ind["feats"].to(self.device)
            ind["mask"] = ind["mask"].to(self.device)
            self.individuals[cid] = ind
        self.pedigree = list(st["pedigree"])
        self.seed_counter = int(st["seed_counter"])
        self.rng.setstate(st["rng_state"])
        self.archive_vecs = [v.to(self.device) for v in st.get("archive_vecs", [])]
        return list(st["current"])

    def _make_pairs(
        self,
        current: list[str],
        vecs: dict[str, torch.Tensor],
    ) -> list[tuple[str, str]]:
        """Pair individuals without replacement.

        If population size is odd (e.g. gen 1 with 9 individuals), the leftover
        individual is left unpaired consistently across all conditions so that
        A=0 and A>0 share the exact same population-size trajectory and no
        double-introgression occurs (review L-2).
        """
        pool = list(current)
        if self.cfg.pairing == "random":
            self.rng.shuffle(pool)
            return [(pool[i], pool[i + 1]) for i in range(0, len(pool) - 1, 2)]

        if self.cfg.pairing == "outcross":
            pairs = []
            while len(pool) >= 2:
                a = pool.pop(0)
                b = max(pool, key=lambda c: 1.0 - float((vecs[a] @ vecs[c]).item()))
                pool.remove(b)
                pairs.append((a, b))
            return pairs

        raise ValueError(f"Unknown pairing: {self.cfg.pairing}")

    def _generate_candidates(
        self,
        current: list[str],
        vecs: dict[str, torch.Tensor],
    ) -> list[dict[str, Any]]:
        cand: list[dict[str, Any]] = []

        if self.cfg.reproduction == "asexual":
            # Mutation-only control (H4): each individual produces offspring via mutation alone
            n_children = len(self.cfg.blend_alphas)
            for pa in current:
                A = self.individuals[pa]
                for ci in range(n_children):
                    f = A["feats"].clone()
                    m = A["mask"].clone()
                    wname = None
                    w_val = 0.0
                    if self.cfg.introgression_weight > 0.0:
                        wname = self.rng.choice(self.cfg.wild_pool)
                        wf, wm = self._wild_feats(wname)
                        w_val = min(0.95, self.cfg.introgression_weight + self.cfg.introgression_step * ci)
                        f, m = blend(f, m, wf, wm, w_val, method=self.cfg.interpolation)
                    cand.append(
                        {
                            "feats": f,
                            "mask": m,
                            "parents": (pa,),
                            "alpha": None,
                            "mutated": False,
                            "mutation_seed": None,
                            "wild": wname,
                            "wild_weight": w_val if wname else None,
                        }
                    )
        else:
            pairs = self._make_pairs(current, vecs)
            for pa, pb in pairs:
                A = self.individuals[pa]
                if pb.startswith("WILD:"):
                    wf, wm = self._wild_feats(pb[5:])
                    B = {"feats": wf, "mask": wm}
                else:
                    B = self.individuals[pb]
                for ci, alpha in enumerate(self.cfg.blend_alphas):
                    xseed = None
                    eff_alpha = float(alpha)
                    if self.cfg.interpolation == "extrapolation":
                        lo, hi = self.cfg.extrapolation_range
                        eff_alpha = float(self.rng.uniform(lo, hi))
                    elif self.cfg.interpolation == "token_crossover":
                        xseed = self._next_seed()
                        eff_alpha = 0.5
                    f, m = blend(
                        A["feats"],
                        A["mask"],
                        B["feats"],
                        B["mask"],
                        eff_alpha,
                        method=self.cfg.interpolation,
                        seed=xseed,
                    )
                    wname = None
                    w_val = 0.0
                    if self.cfg.introgression_weight > 0.0:
                        wname = self.rng.choice(self.cfg.wild_pool)
                        wf, wm = self._wild_feats(wname)
                        w_val = min(0.95, self.cfg.introgression_weight + self.cfg.introgression_step * ci)
                        f, m = blend(f, m, wf, wm, w_val, method="lerp")
                    cand.append(
                        {
                            "feats": f,
                            "mask": m,
                            "parents": (pa, pb),
                            "alpha": eff_alpha,
                            "crossover_seed": xseed,
                            "mutated": False,
                            "mutation_seed": None,
                            "wild": wname,
                            "wild_weight": float(w_val) if wname else None,
                        }
                    )

        # Apply mutation
        if self.cfg.mutation_sigma > 0.0 and cand:
            if self.cfg.mutation_mode == "fixed_one":
                mi = self.rng.randrange(len(cand))
                mseed = self._next_seed()
                cand[mi]["feats"] = mutate(cand[mi]["feats"], cand[mi]["mask"], self.cfg.mutation_sigma, mseed)
                cand[mi]["mutated"] = True
                cand[mi]["mutation_seed"] = mseed
            else:
                for ch in cand:
                    if self.rng.random() < self.cfg.mutation_rate:
                        mseed = self._next_seed()
                        ch["feats"] = mutate(ch["feats"], ch["mask"], self.cfg.mutation_sigma, mseed)
                        ch["mutated"] = True
                        ch["mutation_seed"] = mseed

        return cand

    def _select_candidates(
        self,
        cand: list[dict[str, Any]],
        pop_vecs: list[torch.Tensor],
    ) -> list[int]:
        if len(cand) <= self.cfg.pop_cap:
            return list(range(len(cand)))

        by_pair: dict[tuple[str, ...], list[int]] = {}
        for i, ch in enumerate(cand):
            by_pair.setdefault(ch["parents"], []).append(i)

        if self.cfg.selection == "random":
            picked: list[int] = []
            for idxs in by_pair.values():
                shuffled = list(idxs)
                self.rng.shuffle(shuffled)
                picked.extend(shuffled[: self.cfg.min_per_pair])
            if len(picked) > self.cfg.pop_cap:
                self.rng.shuffle(picked)
                picked = picked[: self.cfg.pop_cap]
            else:
                picked_set = set(picked)
                rest = [i for i in range(len(cand)) if i not in picked_set]
                self.rng.shuffle(rest)
                picked.extend(rest[: max(0, self.cfg.pop_cap - len(picked))])
            picked.sort()
            return picked

        # Novelty selection (with or without archive)
        cand_vecs = [pooled(ch["feats"], ch["mask"]) for ch in cand]
        base_refs = list(pop_vecs)
        if self.cfg.selection == "novelty_archive":
            base_refs.extend(self.archive_vecs)

        picked = []
        picked_vecs: list[torch.Tensor] = []
        k = self.cfg.novelty_k

        def novelty_score(idx: int) -> float:
            v = cand_vecs[idx]
            refs = base_refs + picked_vecs
            if not refs:
                return 1.0
            ref_mat = torch.stack(refs)
            dists = 1.0 - (ref_mat @ v)
            if k == 1 or len(refs) == 1:
                return float(dists.min().item())
            kk = min(k, len(refs))
            topk = torch.topk(dists, k=kk, largest=False).values
            return float(topk.mean().item())

        # Guarantee min_per_pair most novel children per pair (up to pop_cap)
        for idxs in by_pair.values():
            remaining = list(idxs)
            for _ in range(self.cfg.min_per_pair):
                if not remaining or len(picked) >= self.cfg.pop_cap:
                    break
                best = max(remaining, key=novelty_score)
                picked.append(best)
                picked_vecs.append(cand_vecs[best])
                remaining.remove(best)

        # Greedily add most novel remaining candidates one-by-one (updating picked_vecs)
        picked_set = set(picked)
        rest = [i for i in range(len(cand)) if i not in picked_set]
        while rest and len(picked) < self.cfg.pop_cap:
            best = max(rest, key=novelty_score)
            picked.append(best)
            picked_vecs.append(cand_vecs[best])
            rest.remove(best)

        picked.sort()
        return picked

    def run(self, verbose: bool = True) -> dict[str, Any]:
        """Execute (or resume) the full experiment."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.save_sprites:
            self.sprites_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save(self.out_dir / "config.json")

        t0 = time.time()
        founders = self.cfg.resolved_founders()

        if self.state_path.exists():
            current = self._load_state()
            start_gen = max(self.individuals[c]["gen"] for c in current) + 1
            if verbose:
                print(
                    f"[{self.cfg.name}] Resumed from checkpoint: "
                    f"{len(self.individuals)} individuals, next gen={start_gen}",
                    flush=True,
                )
        else:
            start_gen = 1
            feats_list, mask_list, seeds = [], [], []
            for fid, prompt in founders:
                f, m = self.backend.encode_one(prompt + self.cfg.suffix)
                gseed = self._next_seed()
                self.individuals[fid] = {
                    "feats": f,
                    "mask": m,
                    "gen": 0,
                    "parents": None,
                    "alpha": None,
                    "mutated": False,
                    "mutation_seed": None,
                    "wild": None,
                    "wild_weight": None,
                    "prompt": prompt,
                    "gen_seed": gseed,
                }
                feats_list.append(f)
                mask_list.append(m)
                seeds.append(gseed)

            if self.cfg.save_sprites:
                imgs = self.backend.sample_batch(
                    torch.stack(feats_list), torch.stack(mask_list), seeds
                )
                for (fid, _), im in zip(founders, imgs):
                    im.save(self.sprites_dir / f"{fid}.png")

            for fid, prompt in founders:
                self.pedigree.append(
                    {
                        "id": fid,
                        "gen": 0,
                        "parents": None,
                        "alpha": None,
                        "mutated": False,
                        "mutation_seed": None,
                        "wild": None,
                        "wild_weight": None,
                        "prompt": prompt,
                        "gen_seed": self.individuals[fid]["gen_seed"],
                    }
                )
            current = [fid for fid, _ in founders]
            self._save_state(current)
            if verbose:
                print(f"[{self.cfg.name}] gen 0 done ({len(current)} founders)", flush=True)

        for g in range(start_gen, self.cfg.n_gen + 1):
            tg = time.time()
            vecs = {
                cid: pooled(self.individuals[cid]["feats"], self.individuals[cid]["mask"])
                for cid in current
            }
            pop_vecs = [vecs[cid] for cid in current]

            cand = self._generate_candidates(current, vecs)
            picked = self._select_candidates(cand, pop_vecs)

            # Before advancing generation, add current generation to archive (for H5)
            self.archive_vecs.extend(pop_vecs)

            feats_list, mask_list, seeds, meta = [], [], [], []
            for k, idx in enumerate(picked):
                ch = cand[idx]
                cid = f"G{g}-{k + 1:02d}"
                gseed = self._next_seed()
                self.individuals[cid] = {
                    "feats": ch["feats"],
                    "mask": ch["mask"],
                    "gen": g,
                    "parents": ch["parents"],
                    "alpha": ch["alpha"],
                    "crossover_seed": ch.get("crossover_seed"),
                    "mutated": ch["mutated"],
                    "mutation_seed": ch["mutation_seed"],
                    "wild": ch["wild"],
                    "wild_weight": ch["wild_weight"],
                    "prompt": None,
                    "gen_seed": gseed,
                }
                feats_list.append(ch["feats"])
                mask_list.append(ch["mask"])
                seeds.append(gseed)
                meta.append(cid)

            if self.cfg.save_sprites:
                imgs = self.backend.sample_batch(
                    torch.stack(feats_list), torch.stack(mask_list), seeds
                )
                for cid, im in zip(meta, imgs):
                    im.save(self.sprites_dir / f"{cid}.png")

            for cid in meta:
                ind = self.individuals[cid]
                self.pedigree.append(
                    {
                        "id": cid,
                        "gen": g,
                        "parents": list(ind["parents"]),
                        "alpha": ind["alpha"],
                        "crossover_seed": ind.get("crossover_seed"),
                        "mutated": ind["mutated"],
                        "mutation_seed": ind["mutation_seed"],
                        "wild": ind["wild"],
                        "wild_weight": ind["wild_weight"],
                        "prompt": None,
                        "gen_seed": ind["gen_seed"],
                    }
                )

            current = meta
            self._save_state(current)
            if verbose:
                print(
                    f"[{self.cfg.name}] gen {g}/{self.cfg.n_gen} done "
                    f"({len(current)} inds, {time.time() - tg:.1f}s)",
                    flush=True,
                )

        chart_path = None
        if self.cfg.save_chart and self.cfg.save_sprites:
            chart_path = render_family_chart(
                self.pedigree, self.sprites_dir, self.out_dir / "chart.png"
            )

        elapsed = time.time() - t0
        summary = {
            "name": self.cfg.name,
            "seed": self.cfg.seed,
            "n_individuals": len(self.pedigree),
            "n_gen": self.cfg.n_gen,
            "elapsed_sec": round(elapsed, 2),
            "out_dir": str(self.out_dir),
            "chart_path": str(chart_path) if chart_path else None,
        }
        (self.out_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
