"""Rotary position embedding (RoPE) from scratch, rotate-half layout (as in Hugging Face Llama)."""
import torch


def apply_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000) -> torch.Tensor:
    """Rotate query/key vectors by their positions.

    x:         (batch, heads, seq, head_dim), head_dim even
    positions: integer tensor of shape (seq,) or (batch, seq)
    Dimension i is paired with i + head_dim/2 and rotated by angle pos * base^(-2i/head_dim),
    for i = 0 .. head_dim/2 - 1. Returns a tensor with the same shape and dtype as x.
    """
    if x.dim() != 4:
        raise ValueError("x must have shape (batch, heads, seq, head_dim)")
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    half = head_dim // 2
    # Work in float32 so fp16/bf16 inputs keep accurate angles at large positions.
    i = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-2.0 * i / head_dim)                           # (half,)
    angles = positions.to(device=x.device, dtype=torch.float32)[..., None] * inv_freq  # (seq|batch,seq, half)
    if angles.dim() == 2:                                               # (seq, half) -> (1, 1, seq, half)
        angles = angles[None, None]
    elif angles.dim() == 3:                                             # (batch, seq, half) -> (batch, 1, seq, half)
        angles = angles[:, None]
    else:
        raise ValueError("positions must have shape (seq,) or (batch, seq)")
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)               # same angle for i and i + half
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)                              # rotate_half(x)
    return (xf * cos + rotated * sin).to(x.dtype)
