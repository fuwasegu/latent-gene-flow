"""Experiment configuration schema, presets, and founder/wild pools."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

FOUNDER_SETS: dict[str, list[tuple[str, str]]] = {
    "pilot": [
        ("F1", "cute green dragon"),
        ("F2", "blue slime monster"),
        ("F3", "red fox"),
        ("F4", "white owl"),
        ("F5", "purple mushroom monster"),
        ("F6", "yellow chick bird"),
    ],
    "alt": [
        ("F1", "orange tiger"),
        ("F2", "pink turtle"),
        ("F3", "cyan crystal golem"),
        ("F4", "black cat"),
        ("F5", "brown bear"),
        ("F6", "silver robot"),
    ],
}

WILD_POOL: list[str] = [
    "jellyfish monster",
    "cactus monster",
    "spooky ghost",
    "one-eyed eyeball monster",
    "robot cat",
    "skeleton fish",
    "pumpkin monster",
    "octopus monster",
    "snail dragon",
    "moth creature",
    "bat creature",
    "frog monster",
]


@dataclass
class ExperimentConfig:
    """Full specification for a single breeding run."""

    name: str = "baseline"
    seed: int = 101

    # Population & generation parameters
    founder_set: str = "pilot"
    founders: list[tuple[str, str]] | None = None
    wild_pool: list[str] = field(default_factory=lambda: list(WILD_POOL))
    pop_cap: int = 16
    n_gen: int = 20
    blend_alphas: list[float] = field(default_factory=lambda: [0.35, 0.5, 0.65])
    min_per_pair: int = 1

    # Experimental factors (Section 4.1 of docs/research-plan.md)
    # Factor A: gene flow / introgression (0.0 = none; >0.0 = three-way cross)
    introgression_weight: float = 0.0
    introgression_step: float = 0.0  # optional per-child offset (pilot2 used 0.05)

    # Factor B: pairing
    pairing: Literal["random", "outcross"] = "random"

    # Factor C: selection
    selection: Literal["random", "novelty", "novelty_archive"] = "random"
    novelty_k: int = 1  # 1 = min distance (pilot2), >1 = mean of k nearest

    # Controls
    reproduction: Literal["sexual", "asexual"] = "sexual"
    interpolation: Literal["lerp", "slerp", "token_crossover", "extrapolation", "meiosis"] = "lerp"
    extrapolation_range: list[float] = field(default_factory=lambda: [-0.3660254, 1.3660254])
    meiosis_recomb_lambda: float = 1.0  # Poisson mean crossover count per meiosis (K07)

    # Mutation
    mutation_mode: Literal["probabilistic", "fixed_one"] = "probabilistic"
    mutation_rate: float = 0.10
    mutation_sigma: float = 0.15

    # Diffusion model parameters (pinned HF revisions for reproducibility; review L-1)
    model_id: str = "Pinkstack/LiliPixel-V1-190M"
    model_revision: str = "cd635bfd18bd838d0137aa6450e1fbba269a9d9a"
    text_encoder_id: str = "MongoDB/voyage-4-nano"
    text_encoder_revision: str = "587d8d6dcaec029a9779c2098d6af020e4a07c01"
    suffix: str = ", transparent background"
    image_size: int = 32
    steps: int = 30
    guidance: float = 3.0
    batch_size: int = 16

    # Execution & output
    save_sprites: bool = True
    save_chart: bool = True
    save_features: bool = True  # save pooled genotype vectors per gen for fast metrics

    def resolved_founders(self) -> list[tuple[str, str]]:
        if self.founders is not None:
            return [tuple(x) for x in self.founders]
        if self.founder_set not in FOUNDER_SETS:
            raise ValueError(
                f"Unknown founder_set={self.founder_set!r}. "
                f"Available: {sorted(FOUNDER_SETS)}"
            )
        return list(FOUNDER_SETS[self.founder_set])

    def validate(self) -> None:
        if self.pop_cap < 2:
            raise ValueError("pop_cap must be >= 2")
        if self.n_gen < 1:
            raise ValueError("n_gen must be >= 1")
        if not (0.0 <= self.introgression_weight < 1.0):
            raise ValueError("introgression_weight must be in [0.0, 1.0)")
        if self.pairing not in ("random", "outcross"):
            raise ValueError(f"Invalid pairing: {self.pairing}")
        if self.selection not in ("random", "novelty", "novelty_archive"):
            raise ValueError(f"Invalid selection: {self.selection}")
        if self.reproduction not in ("sexual", "asexual"):
            raise ValueError(f"Invalid reproduction: {self.reproduction}")
        if self.interpolation not in ("lerp", "slerp", "token_crossover", "extrapolation", "meiosis"):
            raise ValueError(f"Invalid interpolation: {self.interpolation}")
        if self.meiosis_recomb_lambda < 0.0:
            raise ValueError("meiosis_recomb_lambda must be >= 0.0")
        if self.mutation_mode not in ("probabilistic", "fixed_one"):
            raise ValueError(f"Invalid mutation_mode: {self.mutation_mode}")
        if self.novelty_k < 1:
            raise ValueError("novelty_k must be >= 1")
        self.resolved_founders()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if path.suffix in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("PyYAML is required to save YAML configs.")
            path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        else:
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        valid_fields = set(cls.__dataclass_fields__)
        unknown = set(data) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("PyYAML is required to load YAML configs.")
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data)
