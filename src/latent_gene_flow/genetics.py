"""Genetic operators in diffusion text-conditioning space."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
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


def blend_token_crossover(
    fa: torch.Tensor,
    ma: torch.Tensor,
    fb: torch.Tensor,
    mb: torch.Tensor,
    seed: int,
    p: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Particulate token-wise uniform crossover (K05, §10.4).

    Each token slot t independently inherits (fa[t], ma[t]) with probability 1 - p
    or (fb[t], mb[t]) with probability p. Uses a CPU generator for cross-device
    reproducibility. If no tokens remain active, falls back to parent A.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    choose_b = (torch.rand(fa.shape[0], generator=gen) < p).to(fa.device)
    out = torch.where(choose_b.unsqueeze(-1), fb, fa)
    mask = torch.where(choose_b, mb, ma)
    if not mask.any():
        return fa.clone(), ma.clone()
    return out, mask


def blend(
    fa: torch.Tensor,
    ma: torch.Tensor,
    fb: torch.Tensor,
    mb: torch.Tensor,
    alpha: float,
    method: str = "lerp",
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if method in ("lerp", "extrapolation"):
        return blend_lerp(fa, ma, fb, mb, alpha)
    if method == "slerp":
        return blend_slerp(fa, ma, fb, mb, alpha)
    if method == "token_crossover":
        if seed is None:
            raise ValueError("token_crossover requires a crossover seed")
        return blend_token_crossover(fa, ma, fb, mb, seed=seed, p=0.5)
    raise ValueError(f"Unknown interpolation method: {method!r}")


def pooled_raw(f: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Unnormalized masked mean pooling over token dimension (for Euclidean V_t & R)."""
    w = m.float().unsqueeze(-1)
    denom = w.sum().clamp_min(1.0)
    return (f * w).sum(dim=0) / denom


def pooled(f: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """L2-normalized masked mean pooling over token dimension."""
    return F.normalize(pooled_raw(f, m), dim=0)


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


def meiosis_gamete(
    hap_a: torch.Tensor,
    mask_a: torch.Tensor,
    orig_a: Sequence[int],
    hap_b: torch.Tensor,
    mask_b: torch.Tensor,
    orig_b: Sequence[int],
    recomb_lambda: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], dict[str, Any]]:
    """Form one haploid gamete from a diploid parent via meiosis (Issue #37, K07).

    1. Choose starting template haplotype (H_a or H_b) uniformly at random.
    2. Place k ~ Poisson(recomb_lambda) crossover breakpoints uniformly on the
       L - 1 internal token boundaries (1 .. L - 1). Each breakpoint switches
       the active template haplotype (crossing-over).
    3. Return the resulting haplotype tensor, mask, per-token founder origins,
       and recombination metadata.
    """
    L = int(hap_a.shape[0])
    rng = np.random.default_rng(int(seed))
    init_hap = int(rng.integers(0, 2))
    k = int(rng.poisson(recomb_lambda)) if recomb_lambda > 0.0 and L > 1 else 0
    breakpoints = sorted(int(x) for x in rng.integers(1, L, size=k)) if k > 0 else []

    # Build per-token template selector (False -> H_a, True -> H_b)
    use_b: list[bool] = []
    cur = init_hap
    bp_idx = 0
    n_bp = len(breakpoints)
    for t in range(L):
        while bp_idx < n_bp and breakpoints[bp_idx] == t:
            cur = 1 - cur
            bp_idx += 1
        use_b.append(cur == 1)

    choose_b = torch.tensor(use_b, dtype=torch.bool, device=hap_a.device)
    g_f = torch.where(choose_b.unsqueeze(-1), hap_b, hap_a)
    g_m = torch.where(choose_b, mask_b, mask_a)
    g_orig = [int(orig_b[t]) if use_b[t] else int(orig_a[t]) for t in range(L)]

    if not g_m.any():
        if init_hap == 0:
            g_f, g_m, g_orig = hap_a.clone(), mask_a.clone(), [int(x) for x in orig_a]
        else:
            g_f, g_m, g_orig = hap_b.clone(), mask_b.clone(), [int(x) for x in orig_b]

    meta = {
        "init_hap": init_hap,
        "n_crossovers": len(breakpoints),
        "breakpoints": breakpoints,
    }
    return g_f, g_m, g_orig, meta


def express_diploid(
    hap_a: torch.Tensor,
    mask_a: torch.Tensor,
    hap_b: torch.Tensor,
    mask_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive diploid expression G_expr = (H_a + H_b) / 2 on union mask."""
    return blend_lerp(hap_a, mask_a, hap_b, mask_b, 0.5)


def diploid_heterozygosity(
    hap_a: torch.Tensor,
    mask_a: torch.Tensor,
    hap_b: torch.Tensor,
    mask_b: torch.Tensor,
) -> float:
    """Mean per-token L2 distance between a diploid individual's two haplotypes."""
    union = mask_a | mask_b
    if not union.any():
        return 0.0
    diff = hap_a[union].float() - hap_b[union].float()
    return float(diff.norm(dim=-1).mean().item())


def ancestry_block_lengths(origins: Sequence[int]) -> list[int]:
    """Run-length encoding of contiguous same-founder blocks along a chromosome."""
    if not origins:
        return []
    lengths: list[int] = []
    cur = int(origins[0])
    run = 1
    for x in origins[1:]:
        xi = int(x)
        if xi == cur:
            run += 1
        else:
            lengths.append(run)
            cur = xi
            run = 1
    lengths.append(run)
    return lengths
