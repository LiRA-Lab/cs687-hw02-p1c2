# CS 687 · Homework 2 · Project 1, Checkpoint 2

This is a standalone student repository for Homework 2. It builds the
attention operation, multi-head attention, the transformer block and the
whole decoder-only model, on top of the input layer of Homework 1.

The repository ships the complete Homework 1 code, the tokenizer, the dataset and
the input embedding, with the course's answers inserted. A graphics card is
not required.

## What you must complete

The Colab notebook contains twelve assessed answer cells:

- four short guided-calculation cells;
- four programming-task cells; and
- four Markdown report-response cells.

The programming tasks are:

| task | tagged notebook cell | function or method |
|---|---|---|
| Task 1 | `answer-task-1` | `scaled_dot_product_attention` |
| Task 2 | `answer-task-2` | `MultiHeadAttention.split_heads` and `merge_heads` |
| Task 3 | `answer-task-3` | `TransformerBlock.forward` |
| Task 4 | `answer-task-4` | `LanguageModel.forward` |

All eight code-answer cells contain `NotImplementedError` placeholders. The
surrounding code is supplied complete. The four report cells contain written
response placeholders. Your completed notebook is the authoritative submission;
you do not need to copy its implementations into `.py` files.

## Grading

Homework 2 is graded out of 100 points:

| assessed work | points |
|---|---:|
| Four guided calculations | 16 |
| Task 1: the attention function | 10 |
| Task 2: splitting and merging heads | 6 |
| Task 3: the block | 4 |
| Task 4: the whole model | 4 |
| Four written responses | 60 |
| **Total** | **100** |

All eight code exercises are graded all-or-nothing. Each guided calculation
receives either 4 points or 0 points. Each task receives its points only if it
passes every staff-controlled test of that task. Partially correct code does
not receive partial credit. The written responses are graded separately.

## Google Colab

The notebook, `homework02_colab.ipynb`, is attached to the Moodle assignment
for Homework 2. Download it from there and upload it to Google Colab. Work in that uploaded notebook and save it there; do not
create a new notebook and paste the cells into it, because a new notebook loses
the cell identifiers and metadata that grading depends on. Run the notebook
from top to bottom. Its setup cell clones this repository and installs the
required Python packages. After setup the notebook needs no network access.

The notebook lets you develop all four implementations interactively. A focused
check follows each code-answer cell so that you receive feedback before
continuing. Near the end, a final cell runs all 31 public tests together. Run
these cells inside the notebook: a separate `pytest` process cannot see
definitions that exist only in the notebook kernel.

## Homework workflow

1. Read the Lecture 2 notes.
2. Work through the notebook in order. Complete all four guided-calculation
   cells and the four programming-task cells, and run each immediate check.
3. Restart the runtime and run the complete notebook from top to bottom.
4. Confirm that the final check runs all four calculation checks and reports
   that all 31 public tests pass.
5. Complete the four questions in the notebook's report section,
   using evidence from your notebook run.

Do not modify the tests to make an implementation pass. The tests describe the
required behavior and grading uses a staff-controlled copy. Do not use
`torch.nn.MultiheadAttention` or `torch.nn.functional.scaled_dot_product_attention`
in your answers; the point of the homework is to build what is inside them.

## Protect the notebook structure

Automatic grading depends on the released notebook structure. Follow these
rules while working:

- In a code-answer cell, edit only between `YOUR CODE STARTS HERE` and
  `YOUR CODE ENDS HERE`, and keep both marker lines.
- In a written-answer cell, replace only the placeholder below `**Response:**`.
  Do not remove the response marker.
- Do not delete, duplicate, or reorder supplied cells. You may add separate
  scratch cells for your own experiments.
- Do not convert a supplied code cell to Markdown or a supplied Markdown cell
  to code.
- Do not change notebook metadata, cell tags, stable cell IDs, the assignment
  identifier, or the assignment-version number.
- Do not edit supplied instructions, demonstrations, setup code, checks, or
  code outside marked answer regions.

Cell outputs and execution counts do not matter, because grading runs your
notebook again from a fresh kernel.

If you accidentally change the structure, obtain a fresh copy of the released
notebook and copy only your answers into its designated answer regions. A
submission whose structure has changed is set aside for manual inspection and
loses 20 points, because staff have to repair the file by hand before it can
be graded. An answer that cannot be identified reliably receives zero for that
component.

## Deliverables

- the completed Homework 2 notebook

The completed notebook is the single Homework 2 submission. Save the notebook
in Colab, rename it to `homework02_colab_STUDENTNUMBER.ipynb`, replacing
`STUDENTNUMBER` with your student number, for example
`homework02_colab_21802962.ipynb`, and download it with File > Download >
Download .ipynb. Upload that exact file, and only that file, to the Moodle
assignment for Homework 2. Moodle's account record,
rather than the filename alone, remains the authoritative student identity.
The required filename format is nevertheless mandatory, and a submission
whose file name does not follow it loses 10 points.

A late submission loses 10 points for every hour past the submission time,
and a started hour counts as a whole hour, so a submission ten hours late
receives zero. Moodle's record of the upload time is what counts.

You may submit unanswered work; an unanswered cell receives zero for that
component. An unreadable file or a file that is not an `.ipynb` notebook
cannot be graded and receives a grade of zero.

## Repository layout

```text
README.md            this file
requirements.txt     the Python packages the notebook installs
pytest.ini           the test configuration the notebook's checks use
notebook_support.py  supplied setup and public-test helpers
cs687/               the course package: Homework 1 complete, the four Homework 2 tasks left for you
tests/               inspectable public tests run by the notebook, one file per task
data/                the English–Turkish parallel corpus, used for the untrained sample
notebooks/           the Colab entry point and authoritative code submission
```
