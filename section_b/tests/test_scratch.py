"""Tests for scratch.apply_rope. Run from section_b/: python -m pytest -q tests"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratch import apply_rope  # noqa: E402


def reference(x, positions, base=10000.0):
    """Direct per-pair rotation, written independently of the vectorised version."""
    b, h, s, d = x.shape
    half = d // 2
    out = torch.empty_like(x, dtype=torch.float64)
    pos = positions if positions.dim() == 2 else positions[None].expand(b, s)
    for bi in range(b):
        for t in range(s):
            for i in range(half):
                theta = pos[bi, t].item() * base ** (-2 * i / d)
                c, sn = math.cos(theta), math.sin(theta)
                a, bb = x[bi, :, t, i].double(), x[bi, :, t, i + half].double()
                out[bi, :, t, i] = a * c - bb * sn
                out[bi, :, t, i + half] = bb * c + a * sn
    return out


def test_matches_reference_1d_positions():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    pos = torch.arange(5)
    assert torch.allclose(apply_rope(x, pos).double(), reference(x, pos), atol=1e-5)


def test_matches_reference_batched_positions_and_base():
    torch.manual_seed(1)
    x = torch.randn(2, 2, 4, 6)
    pos = torch.tensor([[0, 1, 2, 3], [7, 3, 100, 5]])
    assert torch.allclose(apply_rope(x, pos, base=500).double(), reference(x, pos, base=500), atol=1e-5)


def test_position_zero_is_identity_and_shape_dtype_kept():
    x = torch.randn(1, 2, 3, 4, dtype=torch.float16)
    y = apply_rope(x, torch.zeros(3, dtype=torch.long))
    assert y.shape == x.shape and y.dtype == torch.float16
    assert torch.equal(y, x)


def test_norm_preserved_and_relative_property():
    torch.manual_seed(2)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    qa = apply_rope(q, torch.tensor([3]))
    assert torch.allclose(qa.norm(), q.norm(), atol=1e-5)
    # q.k after rotation depends only on the distance between positions
    d1 = (apply_rope(q, torch.tensor([10])) * apply_rope(k, torch.tensor([7]))).sum()
    d2 = (apply_rope(q, torch.tensor([53])) * apply_rope(k, torch.tensor([50]))).sum()
    assert torch.allclose(d1, d2, atol=1e-4)


def test_matches_huggingface_llama():
    tr = pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
    torch.manual_seed(3)
    cfg = tr.LlamaConfig(hidden_size=64, num_attention_heads=4, head_dim=16, max_position_embeddings=256,
                         rope_theta=10000.0)
    x = torch.randn(2, 4, 7, 16)
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [9, 8, 7, 30, 31, 32, 100]])
    cos, sin = LlamaRotaryEmbedding(cfg)(x, pos)
    ref, _ = apply_rotary_pos_emb(x, x, cos, sin)
    assert torch.allclose(apply_rope(x, pos), ref, atol=1e-5)


def test_errors():
    with pytest.raises(ValueError):
        apply_rope(torch.randn(1, 1, 2, 5), torch.arange(2))
