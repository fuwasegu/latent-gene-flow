# latent-gene-flow

**Gene flow in the conditioning space of a diffusion model.**
Multi-generational breeding experiments that treat the text-conditioning
feature tensor of a pixel-art diffusion model (LiliPixel-V1-190M) as a
"genome" and the generated sprite as a "phenotype", and ask whether
population-genetics dynamics — drift, gene flow, introgression, founder
effects — reappear in this purely computational substrate.

## Pilot findings (2026-11-27/28, n=1 per condition)

- **Experiment 1 (two-parent blending, random selection):** morphological
  diversity collapsed. By generation 5 the population had converged to
  fox/dog morphs; the color-histogram diversity index fell from 0.057
  (generation 0) to 0.006 (generation 7). Mushroom/dragon/slime lineages
  went extinct by generation 2.
- **Experiment 2 (three-way cross + novelty selection):** every offspring
  additionally received 25–35% of a randomly drawn third species from an
  external pool of 12, combined with maximum-distance pairing and novelty
  selection. Diversity was maintained through generation 10 (0.023), and
  immigrant genes (octopus, cactus, skeleton) established persistent new
  lineages — alongside a novelty-driven founder effect favouring octopus.

## Documents

- [Research plan](docs/research-plan.md) — hypotheses, factorial design,
  metrics, and publication plan for the full study.
- [Related work](docs/related-work.md) — verified prior art (IELDM,
  Diffusion Crossover, QD-Diffusion, Picbreeder, novelty search, …) and
  where this project differs.
- [Pilot paper (Japanese, informal preprint)](paper/) — the 3-page pilot
  write-up that motivated this repository.
- [Pilot code](experiments/pilot/) — the two pilot breeding runs and the
  diversity analysis script.

## Status

Research design phase. The pilot experiments are complete; the factorial
ablation study defined in the research plan is next. Implementation is
developed with agentic coding tools; experiment execution runs on Google
Colab GPUs.

## License / model note

Code in this repository is the author's. The generative model used
(LiliPixel-V1-190M, Pinkstack) is distributed under the OpenMDW-1.1
license; see the model card for terms. This is an independent personal
research project.
