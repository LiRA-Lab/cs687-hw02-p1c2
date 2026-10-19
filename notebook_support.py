"""Operational helpers used by the Homework 2 student notebook.

The notebook keeps the assessed code and the demonstrations visible. This
module holds only the setup, the checks of the guided calculations, and the
running of the public tests, none of which students are asked to write.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable


def prepare_notebook(repo_root: Path) -> Path:
    """Enter the repository, install its requirements, and make it importable."""
    repo_root = repo_root.resolve()
    required = (repo_root / "cs687", repo_root / "tests", repo_root / "requirements.txt")
    if not required[0].is_dir() or not required[1].is_dir() or not required[2].is_file():
        raise RuntimeError(
            "The notebook setup did not locate a Homework 2 repository containing "
            "cs687/, tests/, and requirements.txt."
        )

    os.chdir(repo_root)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        check=True,
    )
    root_text = str(repo_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    print("ready")
    return repo_root


def _is_incomplete(function: Callable[..., object]) -> bool:
    """Return whether an answer still contains its supplied placeholder."""
    return "NotImplementedError" in function.__code__.co_names


# ----------------------------------------------------------------------
# Checks of the four guided calculations
# ----------------------------------------------------------------------

def check_three_token_example(
    scores: object, scaled_scores: object, weights: object, output: object
) -> None:
    """Check the four steps of the notes' three-token example for the query (2, 0)."""
    import torch

    K = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    q = torch.tensor([2.0, 0.0])

    expected_scores = K @ q
    if not torch.allclose(torch.as_tensor(scores, dtype=torch.float).flatten(), expected_scores, atol=1e-4):
        raise AssertionError(
            "The scores are the dot products of the query with each key, one per key."
        )
    expected_scaled = expected_scores / math.sqrt(K.shape[-1])
    if not torch.allclose(torch.as_tensor(scaled_scores, dtype=torch.float).flatten(), expected_scaled, atol=1e-4):
        raise AssertionError(
            "Each score is divided by the square root of the key width, which is 2 here."
        )
    expected_weights = torch.softmax(expected_scaled, dim=-1)
    if not torch.allclose(torch.as_tensor(weights, dtype=torch.float).flatten(), expected_weights, atol=1e-4):
        raise AssertionError(
            "The weights are the softmax of the scaled scores, so they are positive "
            "and sum to one."
        )
    expected_output = expected_weights @ V
    if not torch.allclose(torch.as_tensor(output, dtype=torch.float).flatten(), expected_output, atol=1e-4):
        raise AssertionError(
            "The output is the weighted sum of the three values with those weights."
        )
    print("Scores, scaled scores, weights and output match the notes.")


def check_mask_placement(weights_before: object, weights_after: object) -> None:
    """Check the two weight matrices of the all-zero scores, masked before and after the softmax."""
    import torch

    third = 1.0 / 3.0
    expected_before = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [third, third, third]])
    expected_after = torch.tensor([[third, 0.0, 0.0], [third, third, 0.0], [third, third, third]])

    before = torch.as_tensor(weights_before, dtype=torch.float)
    after = torch.as_tensor(weights_after, dtype=torch.float)
    if before.shape != (3, 3) or after.shape != (3, 3):
        raise AssertionError("Both weight matrices should have shape (3, 3).")
    if not torch.allclose(before, expected_before, atol=1e-4):
        raise AssertionError(
            "With the mask added before the softmax, each row shares its weight "
            "equally among the slots it may see, and every row sums to one."
        )
    if not torch.allclose(after, expected_after, atol=1e-4):
        raise AssertionError(
            "With the softmax taken first over all three scores and the future "
            "zeroed afterwards, every surviving weight is one third."
        )
    print("Both weight matrices match the notes. Row sums before:",
          [round(float(s), 4) for s in before.sum(-1)],
          "after:", [round(float(s), 4) for s in after.sum(-1)])


def check_block_parameter_count(
    attention_params: object,
    feed_forward_params: object,
    norm_params: object,
    block_params: object,
) -> None:
    """Check the parameter count of one block of width 512 with 8 heads against the module."""
    from cs687.block import TransformerBlock

    block = TransformerBlock(d_model=512, n_heads=8)
    actual_attention = sum(p.numel() for p in block.attn.parameters())
    actual_ffn = sum(p.numel() for p in block.ffn.parameters())
    actual_norms = sum(p.numel() for p in block.norm1.parameters()) + sum(
        p.numel() for p in block.norm2.parameters()
    )
    actual_total = sum(p.numel() for p in block.parameters())

    if int(attention_params) != actual_attention:
        raise AssertionError(
            f"The attention of one block has {actual_attention:,} parameters: four "
            "square matrices of side d_model and no biases."
        )
    if int(feed_forward_params) != actual_ffn:
        raise AssertionError(
            f"The feed-forward layer has {actual_ffn:,} parameters: two matrices of "
            "shape d_ff by d_model and d_model by d_ff, plus a bias of width d_ff "
            "and a bias of width d_model."
        )
    if int(norm_params) != actual_norms:
        raise AssertionError(
            f"The two normalizations have {actual_norms:,} parameters: each has a "
            "scale and a shift of width d_model."
        )
    if int(block_params) != actual_total:
        raise AssertionError(
            f"The block has {actual_total:,} parameters in all, the sum of the three parts."
        )
    print(f"The counts match the module. Feed-forward share: {100 * actual_ffn / actual_total:.1f}%,"
          f" attention share: {100 * actual_attention / actual_total:.1f}%.")


def check_attention_cost(scores_1024: object, scores_100k: object, gigabytes_100k: object) -> None:
    """Check the number of scores one block holds and the memory they take."""
    n_heads = 12
    expected_1024 = n_heads * 1024 ** 2
    expected_100k = n_heads * 100_000 ** 2
    expected_gb = expected_100k * 4 / 1e9

    if int(scores_1024) != expected_1024:
        raise AssertionError(
            "At a window of 1024, each of the 12 heads holds one score per pair of "
            "slots, so the count is 12 times 1024 squared."
        )
    if int(scores_100k) != expected_100k:
        raise AssertionError(
            "At a window of 100000 the count is 12 times 100000 squared."
        )
    if abs(float(gigabytes_100k) - expected_gb) > 1e-6 * expected_gb:
        raise AssertionError(
            "Each score takes 4 bytes, and a gigabyte is 10^9 bytes here, so the "
            "memory is the count times 4 divided by 10^9."
        )
    print(f"Correct: {expected_1024:,} scores at 1024 tokens, {expected_100k:,} at "
          f"100000 tokens, which is {expected_gb:,.0f} GB.")


# ----------------------------------------------------------------------
# Attaching the answers and running the public tests
# ----------------------------------------------------------------------

def _run_pytest(path: str, failure_message: str) -> None:
    """Run one public-test target in the current notebook kernel."""
    import pytest

    # A test module imported by an earlier run would keep the earlier answer,
    # so the test modules are reloaded on every run.
    for name in list(sys.modules):
        if name.startswith("test_"):
            del sys.modules[name]

    result = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", path])
    if result != pytest.ExitCode.OK:
        raise AssertionError(failure_message)


def attach_attention(attention_function: Callable[..., object]) -> None:
    """Make the notebook's attention function the one the package uses."""
    import cs687
    import cs687.attention as attention_module

    attention_module.scaled_dot_product_attention = attention_function
    cs687.scaled_dot_product_attention = attention_function


def attach_heads(split_heads: Callable[..., object], merge_heads: Callable[..., object]) -> None:
    """Make the notebook's two methods the ones MultiHeadAttention uses."""
    from cs687.attention import MultiHeadAttention

    MultiHeadAttention.split_heads = split_heads
    MultiHeadAttention.merge_heads = merge_heads


def attach_block_forward(block_forward: Callable[..., object]) -> None:
    """Make the notebook's forward pass the one TransformerBlock uses."""
    from cs687.block import TransformerBlock

    TransformerBlock.forward = block_forward


def attach_model_forward(model_forward: Callable[..., object]) -> None:
    """Make the notebook's forward pass the one LanguageModel uses."""
    from cs687.model import LanguageModel

    LanguageModel.forward = model_forward


def _require_complete(pairs: list[tuple[str, Callable[..., object]]]) -> None:
    incomplete = [name for name, function in pairs if _is_incomplete(function)]
    if incomplete:
        raise AssertionError(
            "Complete and rerun these answer cells first: " + ", ".join(incomplete)
        )


def run_task1_tests(attention_function: Callable[..., object]) -> None:
    """Attach the Task 1 answer and run its public tests."""
    if _is_incomplete(attention_function):
        raise AssertionError(
            "Task 1 is still incomplete. Replace the NotImplementedError in the "
            "answer-task-1 cell, run that cell again, and rerun this check."
        )
    attach_attention(attention_function)
    _run_pytest(
        "tests/test_attention.py",
        "Task 1 has not passed all public tests. Review the failures above.",
    )
    print("Task 1 passed all public tests.")


def run_task2_tests(split_heads: Callable[..., object], merge_heads: Callable[..., object]) -> None:
    """Attach the Task 2 answer and run its public tests. Needs Task 1."""
    _require_complete([("Task 2 (split_heads)", split_heads), ("Task 2 (merge_heads)", merge_heads)])
    attach_heads(split_heads, merge_heads)
    _run_pytest(
        "tests/test_multihead.py",
        "Task 2 has not passed all public tests. Review the failures above.",
    )
    print("Task 2 passed all public tests.")


def run_task3_tests(block_forward: Callable[..., object]) -> None:
    """Attach the Task 3 answer and run its public tests. Needs Tasks 1 and 2."""
    _require_complete([("Task 3", block_forward)])
    attach_block_forward(block_forward)
    _run_pytest(
        "tests/test_block.py",
        "Task 3 has not passed all public tests. Review the failures above.",
    )
    print("Task 3 passed all public tests.")


def run_task4_tests(model_forward: Callable[..., object]) -> None:
    """Attach the Task 4 answer and run its public tests. Needs Tasks 1 to 3."""
    _require_complete([("Task 4", model_forward)])
    attach_model_forward(model_forward)
    _run_pytest(
        "tests/test_model.py",
        "Task 4 has not passed all public tests. Review the failures above.",
    )
    print("Task 4 passed all public tests.")


def run_all_public_tests(
    attention_function: Callable[..., object],
    split_heads: Callable[..., object],
    merge_heads: Callable[..., object],
    block_forward: Callable[..., object],
    model_forward: Callable[..., object],
) -> None:
    """Attach all four answers and run the complete public test suite."""
    _require_complete([
        ("Task 1", attention_function),
        ("Task 2 (split_heads)", split_heads),
        ("Task 2 (merge_heads)", merge_heads),
        ("Task 3", block_forward),
        ("Task 4", model_forward),
    ])
    attach_attention(attention_function)
    attach_heads(split_heads, merge_heads)
    attach_block_forward(block_forward)
    attach_model_forward(model_forward)
    _run_pytest(
        "tests",
        "One or more public tests failed. Review the failures above.",
    )
    print("All 31 public tests passed.")
