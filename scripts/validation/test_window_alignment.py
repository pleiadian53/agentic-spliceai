#!/usr/bin/env python
"""Check that a window's DNA lines up with that window's labels.

Both the training sampler and ``infer_full_gene`` read ``ctx`` extra bases of
sequence around the ``window_size`` positions they are about to label, then
hand the model ``window_size + ctx`` bases.  The model centre-crops ``ctx // 2``
off each end, so output position ``i`` is computed from the sequence centred on
``out_start + i``.

When the window sits against a gene boundary, part of that flank does not
exist and has to be padded.  Padding it symmetrically moves every base by half
the missing amount, which silently mis-registers the sequence against the
labels, the base-model scores and the feature tracks.  These tests pin the
alignment down with pure index arithmetic, so they need neither torch nor a
real gene cache.

Usage:
    python scripts/validation/test_window_alignment.py        # plain run
    pytest scripts/validation/test_window_alignment.py        # or under pytest

It mirrors the index arithmetic of ``SequenceLevelDataset.__getitem__`` and
``infer_full_gene`` rather than importing them, because those modules pull in
torch.  Keep the two in step: if the slicing there changes, change it here.
"""

from __future__ import annotations

import numpy as np
import pytest

W = 5001          # window_size
CTX = 400         # context_padding == the sequence encoder's receptive field


def _sampler_window(gene_len: int, out_start: int) -> tuple[np.ndarray, np.ndarray]:
    """Mirror the slicing in ``SequenceLevelDataset.__getitem__``.

    The "sequence" is each position's own index, so the caller can check
    directly which gene position the model would read at each output slot.

    Returns
    -------
    (sequence_seen, labelled_positions)
        Both of length ``W``.  ``sequence_seen`` is NaN where the model would
        be looking at padding.
    """
    gene = np.arange(gene_len, dtype=float)

    out_start = max(0, min(out_start, gene_len - W))
    out_end = out_start + W

    seq_start = max(0, out_start - CTX // 2)
    seq_end = min(gene_len, out_end + (CTX - CTX // 2))
    seq = gene[seq_start:seq_end]

    total_len = W + CTX
    if seq.shape[0] < total_len:
        padded = np.full(total_len, np.nan)
        offset = (CTX // 2) - (out_start - seq_start)
        padded[offset:offset + seq.shape[0]] = seq
        seq = padded

    crop = (seq.shape[0] - W) // 2           # MetaSpliceModel's centre crop
    return seq[crop:crop + W], np.arange(out_start, out_end, dtype=float)


def _small_gene_window(gene_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Mirror the ``gene_len <= W`` branch of ``infer_full_gene``."""
    gene = np.arange(gene_len, dtype=float)

    total_len = W + CTX
    padded_seq = np.full(total_len, np.nan)
    offset = CTX // 2
    padded_seq[offset:offset + gene_len] = gene

    # base_scores / mm_features are written at [0:gene_len] of a W-long buffer
    padded_base = np.full(W, np.nan)
    padded_base[:gene_len] = gene

    crop = (total_len - W) // 2
    return padded_seq[crop:crop + W], padded_base


@pytest.mark.parametrize(
    "gene_len, out_start",
    [
        (200_000, 50_000),      # interior: both flanks available
        (200_000, 0),           # left flank clipped
        (200_000, 199),         # left flank clipped by one base
        (200_000, 200),         # left flank exactly available
        (200_000, 194_999),     # right flank clipped
        (W + CTX, 0),           # shortest gene the sampler accepts
        (W + CTX, CTX),         # ... and its last legal window
        (W + 1, 0),             # shorter than window + context
    ],
)
def test_sampler_sequence_lines_up_with_labels(gene_len: int, out_start: int) -> None:
    seq, labels = _sampler_window(gene_len, out_start)
    seen = ~np.isnan(seq)
    assert seen.any(), "the window saw no real sequence at all"
    np.testing.assert_array_equal(
        seq[seen], labels[seen],
        err_msg="sequence is shifted relative to the labels at a gene boundary",
    )


@pytest.mark.parametrize("gene_len", [800, 3000, 4500, W])
def test_small_gene_inference_lines_up(gene_len: int) -> None:
    seq, base = _small_gene_window(gene_len)
    both = ~np.isnan(seq) & ~np.isnan(base)
    assert both.sum() == gene_len, (
        "the sequence and the feature tracks do not cover the same positions"
    )
    np.testing.assert_array_equal(
        seq[both], base[both],
        err_msg="sequence is shifted relative to base_scores for a short gene",
    )


def test_symmetric_padding_would_fail() -> None:
    """Guard the guard: the old centred padding really was mis-registered."""
    gene_len, out_start = 200_000, 0
    gene = np.arange(gene_len, dtype=float)
    seq_start = max(0, out_start - CTX // 2)
    seq_end = min(gene_len, out_start + W + (CTX - CTX // 2))
    seq = gene[seq_start:seq_end]

    padded = np.full(W + CTX, np.nan)
    offset = (W + CTX - seq.shape[0]) // 2        # the old, centred pad
    padded[offset:offset + seq.shape[0]] = seq

    crop = CTX // 2
    seen_at_output = padded[crop:crop + W]
    expected = np.arange(out_start, out_start + W, dtype=float)
    seen = ~np.isnan(seen_at_output)
    shift = np.unique(seen_at_output[seen] - expected[seen])
    assert shift.tolist() == [CTX // 4], (
        "expected the centred pad to shift the sequence by ctx/4"
    )


if __name__ == "__main__":
    cases = [
        (200_000, 50_000), (200_000, 0), (200_000, 199), (200_000, 200),
        (200_000, 194_999), (W + CTX, 0), (W + CTX, CTX), (W + 1, 0),
    ]
    for gene_len, out_start in cases:
        test_sampler_sequence_lines_up_with_labels(gene_len, out_start)
        print(f"ok  sampler  gene_len={gene_len:>7}  out_start={out_start:>7}")
    for gene_len in (800, 3000, 4500, W):
        test_small_gene_inference_lines_up(gene_len)
        print(f"ok  short gene inference  gene_len={gene_len:>7}")
    test_symmetric_padding_would_fail()
    print("ok  the old centred pad really was shifted by ctx/4")
    print("\nall alignment checks passed")
