"""Tests for Task 3: the forward pass of TransformerBlock.

The notebook runs these for you. They need Tasks 1 and 2 to be complete,
because the block contains the multi-head attention you built.
"""

import torch

from cs687 import block as block_module


def make(d_model=16, n_heads=4):
    blk = block_module.TransformerBlock(d_model=d_model, n_heads=n_heads, dropout=0.0)
    blk.eval()
    return blk


def test_block_preserves_the_shape():
    out = make()(torch.randn(2, 5, 16))
    assert out.shape == (2, 5, 16), (
        f"A block returns a matrix of the same shape as its input, (2, 5, 16), "
        f"but returned {tuple(out.shape)}."
    )


def test_block_adds_to_the_stream():
    """With the two operations silenced, the block must be the identity.

    This confirms that the block adds its results to the stream instead of
    replacing the stream with them.
    """
    blk = make()
    with torch.no_grad():
        blk.attn.proj.weight.zero_()
        blk.ffn.net[2].weight.zero_()
        blk.ffn.net[2].bias.zero_()
        x = torch.randn(1, 4, 16)
        assert torch.allclose(blk(x), x, atol=1e-6), (
            "When attention and the feed-forward layer both output zero, the "
            "block should return its input unchanged. It does not, so the stream "
            "is being replaced rather than added to."
        )


def test_block_is_pre_norm():
    """Each operation reads a normalized copy and adds back to the raw stream.

    Normalizing after the addition instead is a different model, and this test
    rejects it.
    """
    torch.manual_seed(0)
    blk = make()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        h = x + blk.attn(blk.norm1(x))
        want = h + blk.ffn(blk.norm2(h))
        assert torch.allclose(blk(x), want, atol=1e-6), (
            "The block should compute X' = X + Attn(LN1(X)) and then "
            "X'' = X' + f(LN2(X')), with the normalization applied to the copy "
            "each operation reads."
        )
        post_norm = blk.norm2(h + blk.ffn(h))
        assert not torch.allclose(blk(x), post_norm, atol=1e-3), (
            "The output matches the post-norm arrangement, which normalizes after "
            "the addition. The notes' block normalizes before each operation."
        )


def test_block_is_causal():
    """Changing a later slot must not change an earlier slot's output."""
    torch.manual_seed(0)
    blk = make()
    x = torch.randn(1, 6, 16)
    with torch.no_grad():
        before = blk(x)
        x2 = x.clone()
        x2[:, 4:, :] += 5.0
        after = blk(x2)
    assert torch.allclose(before[:, :4, :], after[:, :4, :], atol=1e-5), (
        "Changing slots 4 and 5 changed an earlier slot's output of the block."
    )
