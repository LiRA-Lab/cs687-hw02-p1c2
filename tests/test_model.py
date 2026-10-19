"""Tests for Task 4: the forward pass of LanguageModel.

The notebook runs these for you. They need Tasks 1 to 3 to be complete,
because the model is built from the blocks you completed.
"""

import torch

from cs687 import model as model_module


def make(vocab_size=50, d_model=32, n_heads=4, n_layers=2, max_len=64):
    m = model_module.LanguageModel(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, max_len=max_len, dropout=0.0,
    )
    m.eval()
    return m


def test_model_output_shape():
    """(B, T) token ids in, (B, T, vocab_size) logits out."""
    logits = make(vocab_size=100)(torch.randint(0, 100, (2, 10)))
    assert logits.shape == (2, 10, 100), (
        f"The logits should have shape (2, 10, 100), one score per vocabulary id "
        f"at every slot, but have shape {tuple(logits.shape)}."
    )


def test_model_is_causal_end_to_end():
    """Changing a later token must not change an earlier slot's logits."""
    torch.manual_seed(0)
    m = make()
    ids = torch.randint(0, 50, (1, 8))
    with torch.no_grad():
        before = m(ids)
        ids2 = ids.clone()
        ids2[0, 5] = (ids2[0, 5] + 7) % 50
        after = m(ids2)
    assert torch.allclose(before[:, :5, :], after[:, :5, :], atol=1e-5), (
        "Changing the token at slot 5 changed the logits of an earlier slot, so "
        "the model reads the future somewhere."
    )


def test_model_matches_its_own_pieces_applied_in_order():
    """Embed, every block in order, the final normalization, then the head."""
    torch.manual_seed(0)
    m = make(vocab_size=11, d_model=16, n_heads=4, n_layers=2, max_len=8)
    ids = torch.randint(0, 11, (2, 6))
    with torch.no_grad():
        x = m.embed(ids)
        for blk in m.blocks:
            x = blk(x)
        want = m.head(m.norm_final(x))
        assert torch.allclose(m(ids), want, atol=1e-6), (
            "The forward pass should apply the embedding, every block in order, "
            "the final normalization, and the head, in that order."
        )
        assert not torch.allclose(m(ids), m.head(x), atol=1e-3), (
            "The output matches the head applied without the final normalization. "
            "The final normalization sits before the head."
        )


def test_every_block_is_used():
    """Silencing one block's output must change the logits, so no block is skipped."""
    torch.manual_seed(0)
    m = make(n_layers=3)
    ids = torch.randint(0, 50, (1, 5))
    with torch.no_grad():
        before = m(ids)
        last = m.blocks[-1]
        last.attn.proj.weight.zero_()
        last.ffn.net[2].weight.zero_()
        last.ffn.net[2].bias.zero_()
        after = m(ids)
    assert not torch.allclose(before, after, atol=1e-4), (
        "Silencing the last block did not change the logits, so the forward pass "
        "does not apply every block."
    )


def test_generate_appends_tokens():
    """The supplied sampler works once the forward pass does."""
    m = make()
    start = torch.randint(0, 50, (1, 3))
    out = m.generate(start, max_new_tokens=7)
    assert out.shape == (1, 10), (
        f"Generating 7 tokens after 3 should give shape (1, 10) but gave "
        f"{tuple(out.shape)}."
    )
    assert torch.equal(out[:, :3], start), "The prompt must be kept at the front."
