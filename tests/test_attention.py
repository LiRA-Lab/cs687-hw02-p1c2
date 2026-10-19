"""Tests for Task 1: scaled_dot_product_attention.

The notebook runs these for you. The first test is the three-token example
that the notes compute by hand, so if you followed that example you already
know the numbers your function must produce. Each test reaches the function
through the module, so that the version the notebook attached is the one
tested.
"""

import math

import pytest
import torch

from cs687 import attention


def attend(*args, **kwargs):
    return attention.scaled_dot_product_attention(*args, **kwargs)


# The three-token example of the notes. The keys and the values are the same
# three vectors, and three queries are asked in turn: one along the first key,
# one along the second, and one that asks for nothing in particular.
Q = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
K = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
V = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

# Each query sees all three tokens, as in the notes, so the mask is off.
EXPECTED_OUTPUT = torch.tensor(
    [[0.8916, 0.5542], [0.5542, 0.8916], [0.6667, 0.6667]]
)


def test_worked_example_from_the_notes():
    """The three queries of the notes, against the same keys and values."""
    out = attend(Q, K, V, causal=False)
    assert out.shape == (3, 2), (
        f"The output should have one row per query, shape (3, 2), but has shape "
        f"{tuple(out.shape)}."
    )
    assert torch.allclose(out, EXPECTED_OUTPUT, atol=1e-3), (
        "The output should match the notes' three-token example row by row. "
        f"Expected\n{EXPECTED_OUTPUT}\nbut received\n{out}"
    )


def test_a_query_with_no_preference_gives_the_plain_average():
    """A zero query scores every key the same, so the output is the average of the values."""
    zero_query = torch.zeros(1, 2)
    out = attend(zero_query, K, V, causal=False)
    assert torch.allclose(out[0], V.mean(dim=0), atol=1e-5), (
        f"With equal scores every weight is one third, so the output should be the "
        f"plain average {V.mean(dim=0).tolist()}, but it is {out[0].tolist()}."
    )


def test_scores_are_divided_by_the_square_root_of_the_key_width():
    """Without the division the example gives different numbers.

    This test recomputes the example with raw scores and asserts that your
    output does not match it.
    """
    raw_weights = torch.softmax(Q @ K.T, dim=-1)
    unscaled_out = raw_weights @ V
    out = attend(Q, K, V, causal=False)
    assert not torch.allclose(out, unscaled_out, atol=1e-3), (
        "The output matches the computation with raw scores, so the scores are "
        "probably not divided by the square root of the key width."
    )


def test_causal_rows_still_sum_to_one():
    """Masking before the softmax keeps each row of the weights a distribution.

    Passing the identity as the values makes the output equal to the weight
    matrix itself, so the weights can be inspected directly.
    """
    weights = attend(Q, K, torch.eye(3), causal=True)
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(3), atol=1e-5), (
        f"Each row of the weights should sum to 1 but the sums are {row_sums.tolist()}. "
        "Rows that sum to less than 1 mean the mask was applied after the softmax."
    )


def test_future_positions_receive_no_weight():
    """With the mask, every weight above the diagonal is exactly zero."""
    weights = attend(Q, K, torch.eye(3), causal=True)
    upper = torch.triu(weights, diagonal=1)
    assert torch.all(upper == 0), (
        f"Slots must give zero weight to later slots, but the weights are\n{weights}"
    )


def test_causal_worked_example():
    """The notes' three tokens with the mask on.

    Slot 0 can only see itself. Slot 1 sees two keys, and slot 2, whose query
    asks for nothing, averages all three values.
    """
    out = attend(Q, K, V, causal=True)
    expected = torch.tensor([[1.0, 0.0], [0.1956, 0.8044], [0.6667, 0.6667]])
    assert torch.allclose(out, expected, atol=1e-3), (
        f"Expected the causal output\n{expected}\nbut received\n{out}"
    )


def test_the_future_cannot_influence_the_past():
    """The property itself, rather than the shape of the mask.

    Changing the keys and values at later slots must leave every earlier
    output exactly unchanged. A function that fails this could let a model
    copy the token it is asked to predict.
    """
    torch.manual_seed(0)
    q = torch.randn(1, 6, 4)
    k = torch.randn(1, 6, 4)
    v = torch.randn(1, 6, 4)

    before = attend(q, k, v, causal=True)

    k2, v2 = k.clone(), v.clone()
    k2[:, 4:, :] += 5.0
    v2[:, 4:, :] += 5.0
    after = attend(q, k2, v2, causal=True)

    assert torch.allclose(before[:, :4, :], after[:, :4, :], atol=1e-6), (
        "Changing slots 4 and 5 changed an output at slots 0 to 3, so information "
        "is flowing from later slots to earlier ones."
    )


def test_without_the_mask_every_slot_sees_every_other():
    weights = attend(Q, K, torch.eye(3), causal=False)
    assert torch.all(weights > 0), (
        "With causal=False no weight should be zero, because every slot may read "
        "every other."
    )
    assert torch.allclose(weights.sum(-1), torch.ones(3), atol=1e-5)


@pytest.mark.parametrize("shape", [(3, 5, 8), (2, 4, 7, 16)])
def test_works_with_any_number_of_leading_axes(shape):
    """The function is called with (B, T, d) and with (B, heads, T, d)."""
    x = torch.randn(*shape)
    out = attend(x, x, x, causal=True)
    assert out.shape == x.shape, (
        f"For input shape {shape} the output should have the same shape, but has "
        f"{tuple(out.shape)}. The leading axes must be left alone."
    )


def test_output_width_follows_the_values():
    """d_v need not equal d_k. The output width is the value width."""
    q = torch.randn(2, 5, 8)
    k = torch.randn(2, 5, 8)
    v = torch.randn(2, 5, 3)
    out = attend(q, k, v, causal=True)
    assert out.shape == (2, 5, 3), (
        f"The output should have shape (2, 5, 3), the value width last, but has "
        f"{tuple(out.shape)}."
    )


def test_output_lies_inside_the_range_of_the_values():
    """A weighted average with nonnegative weights that sum to one cannot
    escape the range spanned by what it averages."""
    torch.manual_seed(1)
    q = torch.randn(1, 5, 4)
    k = torch.randn(1, 5, 4)
    v = torch.randn(1, 5, 4)
    out = attend(q, k, v, causal=True)
    assert torch.all(out <= v.max() + 1e-5) and torch.all(out >= v.min() - 1e-5), (
        "Every output entry should lie between the smallest and the largest value "
        "entry, because the weights are nonnegative and sum to one."
    )


def test_dropout_in_evaluation_mode_changes_nothing():
    """The dropout argument must be applied to the weights, and in evaluation
    mode it is the identity, so the output must equal the output without it."""
    torch.manual_seed(2)
    q = torch.randn(2, 4, 8)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    drop = torch.nn.Dropout(0.5)
    drop.eval()
    assert torch.allclose(attend(q, k, v, dropout=drop), attend(q, k, v), atol=1e-6), (
        "A dropout module in evaluation mode is the identity, so passing it must "
        "not change the output."
    )


def test_single_head_module_runs():
    """CausalSelfAttention is supplied; it works once the function does."""
    layer = attention.CausalSelfAttention(d_model=16, d_head=4, dropout=0.0)
    layer.eval()
    out = layer(torch.randn(2, 7, 16))
    assert out.shape == (2, 7, 4), (
        f"The single-head module should return shape (2, 7, 4) but returned "
        f"{tuple(out.shape)}."
    )
