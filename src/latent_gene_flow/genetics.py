"""Genetic operators in diffusion text-conditioning space."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def blend_lerp(
    fa: torch.Tensor,
    ma: torch.Tensor,
    fb: torch.Tensor,
    mb: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-wise linear interpolation on the union of token masks."""
    both = ma & mb
    out = torch.zeros_like(fa)
    out[both] = (1.0 - alpha) * fa[both] + alpha * fb[both]
    out[ma & ~mb] = fa[ma & ~mb]
    out[mb & ~ma] = fb[mb & ~ma]
    return out, (ma | mb)


def blend_slerp(
    fa: torch.Tensor,
    ma: torch.Tensor,
    fb: torch.Tensor,
    mb: torch.Tensor,
    alpha: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-wise spherical linear interpolation (Slerp) on overlapping tokens.

    Interpolates direction on the hypersphere and linearly interpolates norm.
    Falls back to lerp where tokens are nearly collinear or zero-norm.
    """
    both = ma & mb
    out = torch.zeros_like(fa)
    if both.any():
        a = fa[both]
        b = fb[both]
        na = a.norm(dim=-1, keepdim=True)
        nb = b.norm(dim=-1, keepdim=True)
        ua = a / na.clamp_min(eps)
        ub = b / nb.clamp_min(eps)
        dot = (ua * ub).sum(dim=-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
        omega = torch.acos(dot)
        sin_omega = torch.sin(omega)

        lerp_val = (1.0 - alpha) * a + alpha * b
        s0 = torch.sin((1.0 - alpha) * omega) / sin_omega.clamp_min(eps)
        s1 = torch.sin(alpha * omega) / sin_omega.clamp_min(eps)
        interp_dir = s0 * ua + s1 * ub
        interp_norm = (1.0 - alpha) * na + alpha * nb
        slerp_val = interp_dir * interp_norm

        degenerate = (sin_omega.abs() < 1e-4) | (na < eps) | (nb < eps)
        out[both] = torch.where(degenerate, lerp_val, slerp_val)

    out[ma & ~mb] = fa[ma & ~mb]
    out[mb & ~ma] = fb[mb & ~ma]
    return out, (ma | mb)


def blend(
    fa: torch.Tensor,
    ma: torch.Tensor,
    fb: torch.Tensor,
    mb: torch.Tensor,
    alpha: float,
    method: str = "lerp",
) -> tuple[torch.Tensor, torch.Tensor]:
    if method == "lerp":
        return blend_lerp(fa, ma, fb, mb, alpha)
    if method == "slerp":
        return blend_slerp(fa, ma, fb, mb, alpha)
    raise ValueError(f"Unknown interpolation method: {method!r}")


def pooled(f: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """L2-normalized masked mean pooling over token dimension."""
    w = m.float().unsqueeze(-1)
    denom = w.sum().clamp_min(1.0)
    v = (f * w).sum(dim=0) / denom
    return F.normalize(v, dim=0)


def mutate(
    f: torch.Tensor,
    m: torch.Tensor,
    sigma: float,
    seed: int,
) -> torch.Tensor:
    """Add reproducible Gaussian noise scaled by f.std() on active tokens."""
    if sigma <= 0.0:
        return f
    # Generate noise on CPU for cross-device reproducibility (CUDA vs MPS vs CPU)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(f.shape, generator=gen, dtype=torch.float32).to(f.device, dtype=f.dtype)
    scale = f.std()
    mask_f = m.to(dtype=f.dtype).unsqueeze(-1)
    return f + (sigma * scale) * noise * mask_f
