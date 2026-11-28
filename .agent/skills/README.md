# Agent skills for this project

These skills are vendored from the open-source collection
[K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills)
(SKILL.md format; see the upstream repository for license terms).
They are placed under `.agent/skills/` so Antigravity picks them up in
this workspace.

| Skill | Use in this project |
|---|---|
| `experimental-design` | Factorial design, randomization, sample-size planning for the ablation study (research plan §4). |
| `statistical-power` | Power / minimum-detectable-effect checks for the number of replicates per condition. |
| `scientific-visualization` | Publication-quality figures: diversity time series, pedigree charts. |
| `peer-review` | Structured pre-submission review of the manuscript draft. |
| `citation-management` | BibTeX management and citation verification for the reference list. |
| `colab-operator` | Official `googlecolab/google-colab-cli` skill for provisioning and running GPU experiments on Google Colab. |
| `research-paper-writing` | Manuscript drafting craft for ML-style papers: section-by-section guidance, paragraph flow, claim–evidence alignment, adversarial self-review. Primary writing skill for the paper (LaTeX, English). Vendored from [Master-cai/Research-Paper-Writing-Skills](https://github.com/Master-cai/Research-Paper-Writing-Skills) (MIT). |
| `scientific-writing` | Writing governance: no-fabrication rules, claim–evidence binding, consistency/reference lint scripts. Use alongside `research-paper-writing` when drafting and auditing the manuscript. From K-Dense-AI/scientific-agent-skills. |
| `venue-templates` | Venue-specific LaTeX scaffolds and formatting checks. Use for the arXiv (cs.NE) preprint format. From K-Dense-AI/scientific-agent-skills. |
| `scientific-critical-thinking` | Interpretation discipline for the Results/Discussion: claim–evidence quality, confounders, statistical interpretation, what the data does and does not support. Use when drafting the Discussion against the population-genetics theory. From K-Dense-AI/scientific-agent-skills. |

Fetched and file-verified on 2026-11-28. Paper-writing set added 2026-11-28 (owner decision: AGY drafts the manuscript in LaTeX; Miu reviews).
