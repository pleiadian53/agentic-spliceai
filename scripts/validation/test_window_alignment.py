#!/usr/bin/env python
"""Check that a window's DNA lines up with that window's labels.

The training sampler and ``infer_full_gene`` read ``ctx`` extra bases of sequence
around the ``window_size`` positions they are about to label and hand the model
``window_size + ctx`` bases. The model drops ``ctx // 2`` from each end, so output
slot ``i`` must be computed from the DNA at gene position ``out_start + i``.

When a window sits against a gene boundary, part of that flank does not exist and
is padded. The padding has to go on the side that was cut off. Padding both sides
equally moves every base by half the missing amount, and nothing crashes: the
labels, the base-model scores and the evidence tracks are sliced exactly, so only
the DNA ends up in the wrong place.

These tests run the real classes, so they fail if the padding in the package
changes:

1. ``MetaSpliceModel``: which input slot output slot ``i`` is centred on.
2. ``SequenceLevelDataset`` and ``ShardedSequenceLevelDataset``: the DNA a sample
   carries against the positions its labels come from.
3. ``infer_full_gene``: the DNA each window carries against the positions its
   base scores come from.

Usage:
    python scripts/validation/test_window_alignment.py        # plain run
    pytest scripts/validation/test_window_alignment.py        # or under pytest
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from agentic_spliceai.splice_engine.eval.sequence_inference import infer_full_gene
from agentic_spliceai.splice_engine.meta_layer.data.sequence_level_dataset import (
    GeneIndexEntry,
    SequenceLevelDataset,
    ShardedSequenceLevelDataset,
    _one_hot_encode,
)
from agentic_spliceai.splice_engine.meta_layer.data.shard_packing import (
    pack_gene_cache_to_shards,
)
from agentic_spliceai.splice_engine.meta_layer.models.meta_splice_model_v3 import (
    MetaSpliceConfig,
    MetaSpliceModel,
)

CFG = MetaSpliceConfig(mm_channels=1)
W = CFG.window_size
CTX = CFG.effective_context_padding
N_DRAWS = 60


def _random_dna(length: int, seed: int) -> str:
    return "".join(np.random.RandomState(seed).choice(list("ACGT"), size=length))


# ---------------------------------------------------------------------------
# 1. The model: output slot i is centred on input slot i + ctx // 2
# ---------------------------------------------------------------------------


def test_model_centres_output_on_half_the_context() -> None:
    """Find the inputs one output depends on; their middle is the slot it reads."""
    torch.manual_seed(0)
    model = MetaSpliceModel(CFG).double().eval()
    sequence = torch.zeros(1, 4, W + CTX, dtype=torch.float64, requires_grad=True)
    base_scores = torch.full((1, W, 3), 1.0 / 3, dtype=torch.float64)
    mm_features = torch.zeros(1, CFG.mm_channels, W, dtype=torch.float64)

    slot = W // 2
    logits = model(sequence, base_scores, mm_features, return_logits=True)
    logits[0, slot].sum().backward()

    touched = torch.nonzero(sequence.grad.abs().sum(dim=1)[0]).flatten()
    assert len(touched) > 0, "the output does not depend on the sequence at all"
    assert int(touched.min() + touched.max()) == 2 * (slot + CTX // 2), (
        "the model no longer reads output slot i from input slot i + ctx // 2; "
        "the padding in the sampler and in infer_full_gene assumes that it does"
    )


# ---------------------------------------------------------------------------
# 2. The training sampler
# ---------------------------------------------------------------------------


def _write_gene(tmp_path: Path, length: int, sites: list[int]) -> tuple[GeneIndexEntry, str]:
    """Cache one synthetic gene whose labels are its own position index."""
    dna = _random_dna(length, seed=length)
    path = tmp_path / "gene-TEST.npz"
    np.savez(
        path,
        sequence=dna,
        base_scores=np.full((length, 3), 1.0 / 3, dtype=np.float32),
        mm_features=np.zeros((length, CFG.mm_channels), dtype=np.float32),
        labels=np.arange(length, dtype=np.int64),
        length=length,
    )
    entry = GeneIndexEntry("gene-TEST", path, length, len(sites), np.array(sites, dtype=np.int64))
    return entry, dna


def _npz_dataset(entry: GeneIndexEntry, tmp_path: Path) -> SequenceLevelDataset:
    return SequenceLevelDataset(
        [entry], window_size=W, context_padding=CTX, samples_per_epoch=N_DRAWS
    )


def _sharded_dataset(entry: GeneIndexEntry, tmp_path: Path) -> ShardedSequenceLevelDataset:
    annotations = pl.DataFrame(
        {"gene_id": [entry.gene_id], "gene_name": [entry.gene_id], "chrom": ["chr1"]}
    )
    index_path = pack_gene_cache_to_shards([entry], annotations, tmp_path / "shards")
    return ShardedSequenceLevelDataset(
        index_path, window_size=W, context_padding=CTX, samples_per_epoch=N_DRAWS
    )


@pytest.mark.parametrize("make_dataset", [_npz_dataset, _sharded_dataset])
@pytest.mark.parametrize(
    "length, sites",
    [
        (W + CTX, [2700]),  # shortest gene the sampler accepts: every window is clipped
        (6000, [100, 5900]),  # clipped on one side or the other
        (200_000, [150, 100_000, 199_900]),  # both ends and the interior
    ],
)
def test_sampler_dna_lines_up_with_labels(
    make_dataset: Callable, length: int, sites: list[int], tmp_path: Path
) -> None:
    entry, dna = _write_gene(tmp_path, length, sites)
    dataset = make_dataset(entry, tmp_path)

    n_clipped = 0
    for i in range(N_DRAWS):
        sample = dataset[i]
        out_start = int(sample["labels"][0])  # labels are position indices
        clipped = out_start < CTX // 2 or out_start + W + (CTX - CTX // 2) > length
        n_clipped += clipped

        read_by_model = sample["sequence"].numpy()[:, CTX // 2 : CTX // 2 + W]
        expected = _one_hot_encode(dna[out_start : out_start + W])
        assert np.array_equal(read_by_model, expected), (
            f"window at {out_start} of a {length} nt gene: the DNA is shifted against "
            f"the labels ({'clipped' if clipped else 'interior'} window)"
        )
    assert n_clipped > 0, "no window touched a gene boundary, so nothing was tested"


# ---------------------------------------------------------------------------
# 3. Inference
# ---------------------------------------------------------------------------


class _Recorder:
    """Stands in for the model and keeps what ``infer_full_gene`` feeds it."""

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def __call__(
        self,
        sequence: torch.Tensor,
        base_scores: torch.Tensor,
        mm_features: torch.Tensor,
        return_logits: bool = False,
    ) -> torch.Tensor:
        self.calls.append((sequence[0].numpy().copy(), base_scores[0].numpy().copy()))
        return torch.zeros(1, base_scores.shape[1], 3)


@pytest.mark.parametrize("length", [800, 3000, 4500, W, W + 1, 5200, W + CTX, 12_000])
def test_inference_dna_lines_up_with_base_scores(length: int) -> None:
    dna = _random_dna(length, seed=length)
    gene_onehot = _one_hot_encode(dna)
    # Column 0 carries the position index, column 1 marks a real position (the
    # short-gene branch fills the rest of its window with 1/3).
    base_scores = np.zeros((length, 3), dtype=np.float32)
    base_scores[:, 0] = np.arange(length)
    base_scores[:, 1] = 1.0
    gene = {
        "sequence": dna,
        "base_scores": base_scores,
        "mm_features": np.zeros((length, CFG.mm_channels), dtype=np.float32),
    }

    recorder = _Recorder()
    infer_full_gene(recorder, gene, window_size=W, context_padding=CTX)

    covered = np.zeros(length, dtype=bool)
    for sequence, base in recorder.calls:
        slots = np.where(base[:, 1] == 1.0)[0]
        positions = base[slots, 0].astype(int)
        read_by_model = sequence[:, CTX // 2 + slots]
        assert np.array_equal(read_by_model, gene_onehot[:, positions]), (
            f"{length} nt gene, window starting at {positions[0]}: the DNA is shifted "
            "against the base scores"
        )
        covered[positions] = True
    assert covered.all(), "some positions of the gene were never scored"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
