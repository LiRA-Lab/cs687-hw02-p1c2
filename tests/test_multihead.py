"""Tests for Task 2: split_heads and merge_heads of MultiHeadAttention.

The notebook runs these for you. The contents test and the reference test are
the important ones. They catch the mistake that swaps the wrong pair of axes,
which gives tensors of exactly the right shape holding the wrong numbers.
"""

import torch

from cs687 import attention


def make(d_model, n_heads):
    mha = attention.MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
    mha.eval()
    return mha


def test_split_heads_shape():
    """(B, T, d_model) -> (B, n_heads, T, d_head)."""
    out = make(12, 3).split_heads(torch.randn(2, 5, 12))
    assert out.shape == (2, 3, 5, 4), (
        f"split_heads should return shape (2, 3, 5, 4), the head axis before the "
        f"slot axis, but returned {tuple(out.shape)}."
    )


def test_merge_heads_shape():
    """(B, n_heads, T, d_head) -> (B, T, d_model)."""
    out = make(12, 3).merge_heads(torch.randn(2, 3, 5, 4))
    assert out.shape == (2, 5, 12), (
        f"merge_heads should return shape (2, 5, 12) but returned {tuple(out.shape)}."
    )


def test_merge_undoes_split():
    mha = make(12, 3)
    x = torch.randn(2, 5, 12)
    assert torch.allclose(mha.merge_heads(mha.split_heads(x)), x, atol=1e-6), (
        "merge_heads(split_heads(x)) must give back x exactly."
    )


def test_split_heads_puts_the_right_numbers_in_the_right_heads():
    """The first d_head entries of the width belong to head 0, the next to head 1.

    A tensor of the right shape whose contents are shuffled passes every shape
    test and fails here.
    """
    mha = make(6, 2)
    x = torch.arange(6, dtype=torch.float).view(1, 1, 6)
    heads = mha.split_heads(x)
    assert torch.allclose(heads[0, 0, 0], torch.tensor([0.0, 1.0, 2.0])), (
        f"Head 0 should hold the first three entries of the width, [0, 1, 2], "
        f"but holds {heads[0, 0, 0].tolist()}."
    )
    assert torch.allclose(heads[0, 1, 0], torch.tensor([3.0, 4.0, 5.0])), (
        f"Head 1 should hold the last three entries of the width, [3, 4, 5], "
        f"but holds {heads[0, 1, 0].tolist()}."
    )


def test_forward_preserves_the_width():
    out = make(16, 4)(torch.randn(2, 9, 16))
    assert out.shape == (2, 9, 16), (
        f"The module should return shape (2, 9, 16) but returned {tuple(out.shape)}."
    )


def test_matches_a_head_by_head_reference():
    """Equivalence under identical weights.

    The reference computes each head separately in a plain loop, which is
    slow but plainly correct. The reshaped version must agree with it.
    """
    torch.manual_seed(0)
    d_model, n_heads, T = 16, 4, 6
    d_head = d_model // n_heads
    mha = make(d_model, n_heads)
    x = torch.randn(1, T, d_model)

    with torch.no_grad():
        yours = mha(x)

        q_all = mha.query(x)[0]
        k_all = mha.key(x)[0]
        v_all = mha.value(x)[0]
        outputs = []
        for h in range(n_heads):
            lo, hi = h * d_head, (h + 1) * d_head
            outputs.append(
                attention.scaled_dot_product_attention(
                    q_all[:, lo:hi], k_all[:, lo:hi], v_all[:, lo:hi], causal=True
                )
            )
        reference = mha.proj(torch.cat(outputs, dim=-1)).unsqueeze(0)

    assert torch.allclose(yours, reference, atol=1e-5), (
        "The reshaped computation disagrees with a head-by-head reference that "
        "uses the same weights. The usual cause is swapping the wrong pair of axes."
    )


def test_heads_do_not_leak_into_one_another():
    """Attention inside one head must not see another head's part of the width.

    The projections are set to the identity, and a large value is placed in
    the part of the width that belongs to head 1. Head 0's output must not move.
    """
    torch.manual_seed(0)
    d_model, n_heads = 8, 2
    mha = make(d_model, n_heads)
    with torch.no_grad():
        mha.query.weight.copy_(torch.eye(d_model))
        mha.key.weight.copy_(torch.eye(d_model))
        mha.value.weight.copy_(torch.eye(d_model))

        x = torch.randn(1, 4, d_model)
        q = mha.split_heads(mha.query(x))
        k = mha.split_heads(mha.key(x))
        v = mha.split_heads(mha.value(x))
        before = attention.scaled_dot_product_attention(q, k, v, causal=True)[:, 0]

        x2 = x.clone()
        x2[..., d_model // 2:] += 50.0
        q2 = mha.split_heads(mha.query(x2))
        k2 = mha.split_heads(mha.key(x2))
        v2 = mha.split_heads(mha.value(x2))
        after = attention.scaled_dot_product_attention(q2, k2, v2, causal=True)[:, 0]

    assert torch.allclose(before, after, atol=1e-4), (
        "Changing head 1's part of the width changed head 0's output, so the "
        "heads are not separated correctly."
    )


def test_causality_survives_the_head_machinery():
    """The whole module must still hide the future."""
    torch.manual_seed(0)
    mha = make(16, 4)
    x = torch.randn(1, 6, 16)
    with torch.no_grad():
        before = mha(x)
        x2 = x.clone()
        x2[:, 4:, :] += 5.0
        after = mha(x2)
    assert torch.allclose(before[:, :4, :], after[:, :4, :], atol=1e-5), (
        "Changing slots 4 and 5 changed an earlier slot's output of the multi-head "
        "module."
    )
