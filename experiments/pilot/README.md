# Pilot experiments (2026-11-27/28)

The two dynasty runs that motivated this project, plus the diversity
analysis used for both. Run on Google Colab (T4 / L4) against
LiliPixel-V1-190M with the frozen MongoDB/voyage-4-nano text encoder.

| File | What it is |
|---|---|
| `lilipixel_dynasty.py` | Experiment 1: two-parent blending, random pairing, random selection. 6 founders, population 9, 10 generations. Outcome: diversity collapse (0.057 → 0.006), convergence to fox/dog morphs. |
| `lilipixel_dynasty2.py` | Experiment 2: three-way cross (external pool of 12 species at 25/30/35%), max-distance pairing, novelty selection, stronger mutation. Same founders. Outcome: diversity maintained (0.023 at generation 10), immigrant lineages established, octopus founder effect. |
| `diversity.py` | Per-generation diversity index: mean pairwise cosine distance of L2-normalized RGB color histograms (sprites composited on gray). |

Key implementation notes (lessons carried into the main study design):

- Both scripts save a full pedigree JSON; every individual is reproducible
  from its recipe (parent IDs + blend ratio + generation seed).
- Experiment 2 checkpoints the full population state after every
  generation (`state.pt`) after the first attempt died with a lost
  connection and produced nothing. Long Colab runs need checkpoints.
- Experiment 1 recovered only 74 of 96 sprites after a session expiry;
  the pedigree and chart were complete, and individuals remain
  reproducible from recipes.

Raw outputs (sprites, charts, pedigree JSON) are not in this snapshot;
they are reproducible from the scripts and seeds.
