# 2. How a prediction is computed

[Page 1](01_running_a_base_model.md) showed that one command turns a gene name into a table with a row for every nucleotide. This page opens that command up. It follows the same gene, DGCR6, through the five steps in between, and then explains how the same steps are repeated to cover a whole genome.

**Before this page:** [running a base model](01_running_a_base_model.md).

The steps are described for OpenSpliceAI and SpliceAI, which work the same way. The last section says what is different for a predictor built on a foundation model.

## Step 1: from a gene name to a sequence

The model reads letters, so the first job is to find them.

1. **Look the gene up in the annotation.** This gives its chromosome, its first and last coordinates and its strand. For DGCR6: chromosome 22, 18,906,320 to 18,912,088, forward strand.
2. **Cut that stretch out of the reference genome.** This gives 5,769 letters.
3. **If the gene is on the reverse strand, reverse-complement the letters**, so that the model always reads a gene in the direction it is transcribed. DGCR6 is on the forward strand, so nothing changes here.

The annotation used is the one the model was trained with. That matters in one way: a gene that annotation does not list is not found by name. It can still be scored by giving its coordinates ([page 1](01_running_a_base_model.md#a-region-that-is-not-a-gene-in-the-models-annotation)).

!!! info "Gene sequence or pre-mRNA?"
    The papers behind these models describe the input as a pre-mRNA sequence. That is the same string of letters used here. A pre-mRNA is the unspliced copy of a gene, introns included, so its letters are those of the gene's stretch of DNA read in the direction of transcription (with `T` where the RNA has `U`). It is read from the reference genome, not from sequenced RNA. It is not the mature mRNA, which has already lost its introns and, with them, the splice sites the model looks for. For a gene with several transcripts, the gene's stretch can be longer than any one pre-mRNA; [page 2a](02a_gene_span_and_transcript_span.md) shows when that matters.

## Step 2: cut the sequence into blocks, each with its surroundings

The model does not take a gene of any length in one piece. It takes a fixed-size window and returns scores for the middle of it.

![A gene is cut into consecutive blocks of 5,000 nucleotides. Each block is given to the model with the 5,000 nucleotides before it and the 5,000 after it. The model returns three probabilities for each of the 5,000 positions of the block only.](../images/base-layer-blocks.svg)

***Figure 1.** From a gene to per-nucleotide scores. The gene is cut into blocks of 5,000 nucleotides. Each block is shown to the model with 5,000 nucleotides on either side, so that a site can be judged by its surroundings, and scores come back for the block only. Past the ends of the gene the surroundings are blank.*

So the sequence is cut into consecutive blocks of 5,000 nucleotides, and each block is handed over with 5,000 nucleotides on either side. Those surroundings are called the context. They are there because whether a position is a splice site depends on what lies far from it: the other end of the exon, the branch point, the next exon. The model scores only the block, and uses the context to do it.

DGCR6 has 5,769 nucleotides, so it becomes two blocks. The second block has only 769 real letters, and the rest is filled with blanks.

Two details are easy to miss:

- **Past the ends of the gene, the context is blank.** The window is filled from the gene's own sequence, not from the genome beyond it. The first positions of a gene are therefore scored with nothing upstream of them. This is how the models were trained: on the transcript alone, with blanks on either side, so prediction does the same.
- **Before it reaches the model, each letter becomes four numbers.** `A` is `1,0,0,0`, `C` is `0,1,0,0`, and so on, and a blank is `0,0,0,0`. A window of 15,000 letters is an array of 15,000 by 4.

## Step 3: run the model

Each window goes through the model, and three probabilities come back for each of the block's 5,000 positions.

Both OpenSpliceAI and SpliceAI are distributed as five separately trained copies of the same network. All five score every window and their answers are averaged, which is steadier than any one of them.

OpenSpliceAI runs on a GPU when one is available, including the GPU in an Apple Silicon laptop, and otherwise on the CPU.

## Step 4: put the scores back on the genome

The model's output is just a list in the order it read the sequence: first position, second position, and so on. Each entry has to be given back its genome coordinate.

![Two panels for a five-nucleotide gene at coordinates 100 to 104. On the forward strand, output index 0 maps to coordinate 100. On the reverse strand the order is mirrored and index 0 maps to 104.](../images/base-layer-strand-map.svg)

***Figure 2.** Putting scores back on the genome. A reverse-strand gene is handed to the model already reverse-complemented, so the first score returned belongs to the gene's highest coordinate. One function, `genomic_positions_for_indices`, holds this rule for the whole base layer.*

For a forward-strand gene this is simple counting up from the gene's start. For a reverse-strand gene the sequence was flipped in step 1, so the first score belongs to the gene's *last* coordinate and the counting runs downward.

Getting this wrong does not cause an error. It places every score at the mirror image of where it belongs, and the model then appears to score zero at every true site. [Page 4](04_positions_and_coordinates.md) covers the convention and how to check it.

The blank fill from step 2 is dropped here: any position outside the gene's coordinates is discarded.

## Step 5: the table

What is left is one row per nucleotide of the gene.

| Column | Meaning |
|---|---|
| `chrom`, `position`, `strand` | where the nucleotide is; `position` is 1-based |
| `gene_id`, `gene_name`, `gene_start`, `gene_end` | the gene it was scored as part of |
| `donor_prob`, `acceptor_prob`, `neither_prob` | the three probabilities, which sum to 1 |

For DGCR6 that is 5,769 rows, of which eight have a high donor or acceptor score.

Where two genes overlap, a nucleotide is scored once for each gene, and appears in the table once for each. The scores can differ, because each gene was read with its own surroundings and possibly on its own strand.

## Scaling to a genome

The five steps are the same for 20,000 genes as for one. What changes is that the result no longer fits in memory and the run takes hours, so two things are added: the work is done in pieces, and each piece is saved as soon as it is finished.

**Chunks.** The genes are sorted by chromosome and position and cut into chunks, 500 genes each by default. One chunk is loaded, scored and written to disk before the next begins, so memory use stays at one chunk however many genes there are.

**Resume.** Before scoring a chunk, the workflow looks for that chunk's file. If it is there, the chunk is skipped. A run that stops halfway, for any reason, is restarted with the same command plus `--resume` and continues from the first unfinished chunk.

**A record of every gene.** Alongside the scores, the workflow keeps a manifest: one line per gene saying whether it was processed, how many positions it produced, and why it failed if it did.

| File | What it holds |
|---|---|
| `predictions_chunk_000.tsv`, `_001`, … | the scores for one chunk of genes |
| `manifest.tsv` | one line per gene: processed or failed, and why |
| `summary.json` | totals: genes, positions, chunks run, chunks skipped, running time |

There are two ways to start it.

```bash
# to try it: results go to a time-stamped folder under output/
agentic-spliceai-predict --base-model openspliceai --chunk-size 500 --chromosomes 22

# for the meta layer: one file per chromosome, in the place later stages read from
python examples/base_layer/05_genome_precomputation.py --all --resume
```

The second runs the same workflow one chromosome at a time and converts each chromosome's result to a single compact file, `predictions_chr22.parquet` and so on. That directory is the input to the meta layer ([Stage 2 of the workflow](../workflows/meta_layer/02_base_scoring.md)).

Chunk size is the setting to change if memory is short: smaller chunks use less at a time and write more often. The [notes on memory at genome scale](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/base_layer/docs/genome_scale_memory_management.md) go into the details.

## What is different for a foundation-model predictor

`splicebert_classifier` keeps steps 1, 4 and 5 and replaces the middle.

| Step | OpenSpliceAI, SpliceAI | SpliceBERT-derived predictor |
|---|---|---|
| 1. Gene to sequence | the same | the same |
| 2. Windows | blocks of 5,000 with 5,000 of context each side | overlapping windows of the size the foundation model accepts, with the overlaps stitched back together |
| 3. Model | five copies of one network, averaged | SpliceBERT turns each nucleotide into a vector of 512 numbers; a small classifier turns each vector into three probabilities |
| 4. Back to coordinates | the same function | the same function |
| 5. Table | the columns above | the same required columns |

The classifier's output is also passed through a temperature: one learned number for each of the three classes, which softens or sharpens the probabilities so that they are better matched to how often the model is right.

That the two kinds of model can differ so much in the middle and still be interchangeable is the point of the next page.

**Next: [Adding a base model](03_adding_a_base_model.md)**
