"""Model backends: LiliPixel-V1-190M (CUDA/MPS/CPU) and a fast deterministic MockBackend."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Protocol
import urllib.request

import numpy as np
from PIL import Image
import torch


class GenerativeBackend(Protocol):
    device: str

    def encode_one(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...

    def sample_batch(
        self,
        feats: torch.Tensor,
        mask: torch.Tensor,
        seeds: list[int],
    ) -> list[Image.Image]: ...


def detect_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LiliPixelBackend:
    """Production backend wrapping Pinkstack/LiliPixel-V1-190M + MongoDB/voyage-4-nano."""

    PIPELINE_URL = "https://huggingface.co/{model_id}/raw/{revision}/pipeline.py"

    def __init__(
        self,
        model_id: str = "Pinkstack/LiliPixel-V1-190M",
        model_revision: str = "cd635bfd18bd838d0137aa6450e1fbba269a9d9a",
        text_encoder_id: str = "MongoDB/voyage-4-nano",
        text_encoder_revision: str = "587d8d6dcaec029a9779c2098d6af020e4a07c01",
        device: str = "auto",
        image_size: int = 32,
        steps: int = 30,
        guidance: float = 3.0,
        batch_size: int = 16,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.device = detect_device(device)
        self.image_size = image_size
        self.steps = steps
        self.guidance = guidance
        self.batch_size = batch_size
        self.model_revision = model_revision
        self.text_encoder_revision = text_encoder_revision

        from huggingface_hub import snapshot_download

        model_local_dir = snapshot_download(repo_id=model_id, revision=model_revision)
        text_encoder_local_dir = snapshot_download(
            repo_id=text_encoder_id, revision=text_encoder_revision
        )

        pipeline_path = Path(model_local_dir) / "pipeline.py"
        if not pipeline_path.exists():
            cache_root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "latent_gene_flow"
            cache_root.mkdir(parents=True, exist_ok=True)
            pipeline_path = cache_root / f"lilipixel_pipeline_{model_revision[:12]}.py"
            if not pipeline_path.exists():
                url = self.PIPELINE_URL.format(model_id=model_id, revision=model_revision)
                urllib.request.urlretrieve(url, pipeline_path)

        spec = importlib.util.spec_from_file_location("lilipixel_pipeline", pipeline_path)
        assert spec is not None and spec.loader is not None
        lp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lp)
        self.lp = lp

        if self.device == "cuda":
            self.amp_dtype = torch.bfloat16
            model_dtype = torch.bfloat16
        elif self.device == "mps":
            self.amp_dtype = torch.float16
            model_dtype = torch.float32
        else:
            self.amp_dtype = torch.float32
            model_dtype = torch.float32

        self.model = lp.load_pixel_art_dit(model_local_dir, device=self.device, dtype=model_dtype)
        self.tokenizer, self.text_encoder = lp.load_text_encoder(
            text_encoder_local_dir, device=self.device
        )

    def encode_one(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        feats, mask = self.lp.encode_prompts(
            self.tokenizer, self.text_encoder, [prompt], self.model.text_len, self.device
        )
        return feats[0].float(), mask[0].bool()

    @torch.no_grad()
    def _sample_chunk(
        self,
        feats: torch.Tensor,
        mask: torch.Tensor,
        seeds: list[int],
    ) -> list[Image.Image]:
        dev = torch.device(self.device)
        B = feats.shape[0]
        xs = []
        for s in seeds:
            gen = torch.Generator(device=dev).manual_seed(int(s))
            xs.append(
                torch.randn(1, self.model.in_channels, self.image_size, self.image_size, device=dev, generator=gen)
            )
        x = torch.cat(xs, dim=0)
        ts = torch.linspace(1.0, 0.0, self.steps + 1, device=dev)
        feats2 = torch.cat([feats, feats], dim=0)
        mask2 = torch.cat([mask, mask], dim=0)
        drop2 = torch.cat(
            [
                torch.zeros(B, dtype=torch.bool, device=dev),
                torch.ones(B, dtype=torch.bool, device=dev),
            ]
        )
        use_autocast = self.device == "cuda"
        for i in range(self.steps):
            xi = torch.cat([x, x], dim=0)
            t = ts[i].expand(2 * B)
            if use_autocast:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    v = self.model(xi, t, feats2, mask2, drop2)
            else:
                v = self.model(xi, t, feats2, mask2, drop2)
            v = v.float()
            vc, vu = v.chunk(2)
            v = vu + self.guidance * (vc - vu)
            x = x + (ts[i + 1] - ts[i]) * v
        return self.lp.decode_latents(x)

    @torch.no_grad()
    def sample_batch(
        self,
        feats: torch.Tensor,
        mask: torch.Tensor,
        seeds: list[int],
    ) -> list[Image.Image]:
        images: list[Image.Image] = []
        total = feats.shape[0]
        for start in range(0, total, self.batch_size):
            end = min(start + self.batch_size, total)
            images.extend(self._sample_chunk(feats[start:end], mask[start:end], seeds[start:end]))
        return images


class MockBackend:
    """Fast deterministic backend for unit tests and local dry-runs."""

    def __init__(
        self,
        text_len: int = 16,
        dim: int = 64,
        image_size: int = 32,
        device: str = "cpu",
    ) -> None:
        self.text_len = text_len
        self.dim = dim
        self.image_size = image_size
        self.device = device

    def encode_one(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n_tokens = max(3, min(self.text_len, len(prompt.split()) + 2))
        feats = torch.zeros(self.text_len, self.dim, dtype=torch.float32)
        feats[:n_tokens] = torch.randn(n_tokens, self.dim, generator=gen)
        mask = torch.zeros(self.text_len, dtype=torch.bool)
        mask[:n_tokens] = True
        return feats.to(self.device), mask.to(self.device)

    def sample_batch(
        self,
        feats: torch.Tensor,
        mask: torch.Tensor,
        seeds: list[int],
    ) -> list[Image.Image]:
        images: list[Image.Image] = []
        S = self.image_size
        for i in range(feats.shape[0]):
            f = feats[i][mask[i]].detach().cpu().float()
            vec = f.mean(dim=0) if f.numel() > 0 else torch.zeros(self.dim)
            # Map conditioning vector to deterministic primary/secondary RGB colors + shape
            r = int(torch.sigmoid(vec[0] * 2.0).item() * 235 + 10)
            g = int(torch.sigmoid(vec[1] * 2.0).item() * 235 + 10)
            b = int(torch.sigmoid(vec[2] * 2.0).item() * 235 + 10)
            r2 = int(torch.sigmoid(vec[3] * 2.0).item() * 235 + 10)
            g2 = int(torch.sigmoid(vec[4] * 2.0).item() * 235 + 10)
            b2 = int(torch.sigmoid(vec[5] * 2.0).item() * 235 + 10)

            arr = np.zeros((S, S, 4), dtype=np.uint8)
            yy, xx = np.mgrid[0:S, 0:S]
            cx, cy = S / 2.0, S / 2.0
            rx = max(4.0, (0.25 + 0.2 * torch.sigmoid(vec[6]).item()) * S)
            ry = max(4.0, (0.25 + 0.2 * torch.sigmoid(vec[7]).item()) * S)
            body = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            arr[body] = [r, g, b, 255]
            stripe = body & (((xx + yy) % 6) < 2)
            arr[stripe] = [r2, g2, b2, 255]
            images.append(Image.fromarray(arr, mode="RGBA"))
        return images
