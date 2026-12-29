# How the meta layer works

A base model reads DNA and gives every nucleotide three scores: how likely it is to be a **donor** (the position where an intron starts), an **acceptor** (where an intron ends), or neither. The meta layer takes those scores and re-reads them in the light of measured biology.

This page explains the design from the ground up: what the meta layer reads, the network that reads it, how its answer is combined with the base model's, and why one network serves several different questions.

To follow it you need to know what a convolutional network is and what a probability is. Everything else is introduced where it is first used.

**Status:** M1-S and M2-S are promoted; M3-S is the research deliverable for novel sites. M4, which asks about change under perturbation, needs a different output and is covered in section 7.

*Related: [the system on one page](../meta_layer/ARCHITECTURE.md) · [what each model asks](../meta_layer/methods/00_model_variants_m1_m4.md) · [measured results](../meta_layer/results/README.md) · [naming convention](../meta_layer/methods/naming_convention.md)*

---

## 1. The job, in one example

Take one position that really is a splice site, but lies outside the transcript the base model was trained on. Four sources say different things about it. The numbers are illustrative.

| Source | Says |
|---|---|
| Base model | donor 0.05: probably not a site |
| DNA around it | a plausible donor motif |
| Conservation | the position is conserved across species |
| RNA-seq junction reads | reads in normal tissues splice exactly here |

The base model saw only the DNA, and was trained to call this position negative. The meta layer sees all four.

![One stretch of DNA with three positions. The base model scores a canonical site 0.97, a real site outside the reference transcript 0.05 and a look-alike motif 0.40. Evidence rows show what was measured at each. The meta layer returns 0.99, 0.86 and 0.03](../images/meta-layer-overview.svg)

***Figure 1.** What the meta layer does at three positions on one stretch of DNA. The base model, reading sequence only, scores each position. The meta layer reads the sequence, those scores and the measured evidence together, raises the real site the base model scored low and lowers the look-alike that has no support. Its answer keeps the base model's format: a donor, acceptor and neither score for every nucleotide. Values are illustrative.*

Two things in that picture are design decisions rather than accidents.

**The base model is frozen.** It is run once and never retrained. Any model that produces the three scores can take its place.

**The answer keeps the base model's format.** The meta layer returns the same three scores for every nucleotide. So anything that consumes base-model scores, such as evaluation, variant scoring or the Lab UI, consumes meta-layer scores unchanged.

## 2. What it reads

Three inputs, each with a value at every nucleotide of the window:

1. **The DNA sequence**, as four channels, one per letter.
2. **The base model's three scores.**
3. **Nine evidence channels**, drawn from measurements rather than from sequence.

![Nine tracks aligned under a window of DNA that contains the end of an exon and its donor site. Conservation tracks are high over the exon, histone and accessibility tracks form broad humps, the two junction tracks are empty except for a sharp mark at the donor site, and the protein-binding track shows blocks near the site](../images/meta-layer-evidence-channels.svg)

***Figure 2.** The nine evidence channels, drawn over one stretch of DNA that contains the end of an exon and its donor site. Junction reads mark a single base, while histone and accessibility signals spread over hundreds of bases. M1-S and M2-S read all nine. M3-S reads seven, because the two junction rows (in red) are its training label and it must not see them. Shapes are schematic.*

| Channel | What was measured |
|---|---|
| `phylop_score`, `phastcons_score` | conservation: how little the position has changed across species |
| `h3k36me3_max`, `h3k4me3_max` | two histone marks, the maximum across tissues |
| `atac_max`, `dnase_max` | chromatin accessibility, the maximum across tissues |
| `junction_log1p`, `junction_has_support` | RNA-seq reads that splice at this exact position |
| `rbp_n_bound` | how many RNA-binding proteins were observed bound here |

Notice the difference in shape. Junction reads mark a single base. Histone and accessibility signals spread over hundreds. That difference turns out to matter a great deal, and section 8 returns to it.

!!! note "What a zero means"
    A track that cannot be read at all raises an error (the `strict_channels` setting), so a failed download can never pass for a measurement. Inside a track that was read, though, a zero has two possible meanings: the assay measured nothing there, or the track has no data at that position, which is also stored as zero. The model is not told which. For most channels the two are close in meaning; for conservation they are not, since a score of zero means "evolving neutrally" and a gap means "no alignment".

**Not to be confused with the feature table.** A separate, wider table of about 100 columns is computed at sampled positions for tabular baselines and feature-importance studies. It is described in the [feature catalog](../multimodal_feature_engineering/feature_catalog.md), and nothing on this page reads it.

!!! info "A tenth modality that exists and is switched off"
    Features from a genomic foundation model (`fm_embeddings`, by default Evo2 7B) are implemented for the feature table: six principal components of the embedding, its length, and how much it differs from its neighbours. They were left out by choice. On one GPU, extracting two chromosomes at sampled positions took about 33 hours after about 17.5 hours to fit the reduction, the six components keep 30% of the variance, and no comparison with and without them has been run. They were never connected to the dense path, so no promoted model uses them. Script: [`07_streaming_fm_scalars.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/07_streaming_fm_scalars.py); [notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/fm_embeddings/fm-embeddings-tutorial.md).

## 3. The network

![Three inputs feed two encoders. The DNA sequence goes to a sequence encoder of eight dilated convolution blocks. The evidence channels and base scores go together to a signal encoder of four blocks. A fusion stage combines them into three numbers per position, which are blended with the base model's scores to give the refined scores](../images/meta-layer-network.svg)

***Figure 3.** The network. One encoder reads the DNA sequence and another reads the base scores together with the evidence channels. Their outputs are combined, and the result is blended with the base model's own scores. It has about 367,000 parameters, a hidden width of 32, and is trained on windows of 5,001 bases. The base model is frozen and is not part of this network.*

| Part | Reads | Design |
|---|---|---|
| Sequence encoder | the DNA | 8 residual dilated convolution blocks; each position sees 400 bases of context |
| Signal encoder | base scores and evidence channels together | 4 convolution blocks |
| Fusion | both encoders, side by side | 4 convolution blocks, ending in 3 numbers per position |
| Blend | those 3 numbers and the base model's scores | one learned weight, one learned temperature per class |

It is deliberately small: about 367,000 parameters at hidden width 32, trained on windows of 5,001 bases. The base model already supplies long-range sequence context, so the meta layer does not need to rediscover it. Larger and attention-based fusion designs [were tried and did not help](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m2/architecture_and_inductive_bias_lessons.md).

The base model's scores enter as three more channels of the signal encoder, which is why there are two encoders and not three. (An older configuration gave them an encoder of their own; the code keeps it and labels it legacy.)

This design is registered as `concat_fusion`. A second, `xattn_fusion`, is kept for comparison. The loader picks the right class from the saved configuration, so no caller names an architecture.

## 4. The blend

The network does not get the last word. Its output is combined with the base model's scores, and that combination is what the model reports.

Write $z$ for the network's three numbers at a position, $b$ for the base model's three probabilities there, $\alpha$ for a learned weight between 0 and 1, and $T$ for three learned temperatures, one per class. The output probabilities $p$ are

$$
p = \mathrm{softmax}\!\left(\frac{\alpha\, z + (1-\alpha)\,\log b}{T}\right).
$$

In words: take a weighted mix of the network's opinion and the logarithm of the base model's opinion, divide each class by its temperature, and turn the result back into probabilities that sum to 1.

![Left: the donor score at one position three ways, base model 0.05, network alone 0.97, after the blend 0.53. Right: the learned blend weight for each promoted model, 0.43 for M1-S, 0.50 for M2-S and 0.58 for M3-S](../images/meta-layer-blend.svg)

***Figure 4.** How the network's opinion and the base model's are blended. The blend multiplies the two opinions where an average would add them, so a confident call needs both to lean the same way. The left panel is an illustrative position computed with the real blend: base 0.05, network 0.97, output 0.53.*

Follow the example on the left, which uses M2-S's own learned values. The base model says 0.05. The network, left to itself, would say 0.97. The blended output is 0.53.

Why not something closer to 0.97? Because mixing in log space **multiplies** the two opinions instead of averaging them. With $\alpha = 0.5$ the result is proportional to the geometric mean of the two, and a geometric mean is pulled hard towards the smaller number. A confident call needs both voices to lean the same way.

That is the point of the design. The base model stays in the answer as a prior, and the network learns a correction to it and does not relearn splicing from scratch.

**What the learned weights say.** The right panel is read from the promoted checkpoints. M1-S leans most on the base model, which fits a task where the base model is already strong. M3-S leans most on its own network, which fits a task the base model was never trained for.

**What the temperatures do.** A temperature above 1 softens a class's scores and one below 1 sharpens them. They are learned along with everything else and take the place of a separate calibration step.

## 5. One network, different questions

The same network is trained several times, once per question. What changes between them is not the architecture.

| Model | Question | Trained on |
|---|---|---|
| **M1-S** | Is this one of the canonical sites? | MANE annotation |
| **M2-S** | Is this a site, including ones outside the reference transcript? | Ensembl annotation |
| **M3-S** | Is this a site that no annotation records? | junction-supported positions absent from every annotation; annotated positions are left out of the loss |

The sharpest difference is the role of one kind of evidence.

![Two panels. For M1-S and M2-S, RNA-seq junction reads sit among the inputs and the label is annotated splice sites. For M3-S, junction reads are removed from the inputs and become the label](../images/meta-layer-junction-role.svg)

***Figure 5.** The same junction reads play opposite roles. For M1-S and M2-S they are an input. For M3-S they define the label, so they are taken out of the inputs: a model that could read them would simply copy its answer. Moving them from input to label is a configuration change, not a new network.*

For a site in no annotation, junction reads are the only sign that it exists, so they have to be the label. A model that could also read them as input would copy the answer and learn nothing. So M3-S reads seven channels, not nine.

These are separate models with separate weights, not heads on a shared trunk. The role of junction evidence differs too much between them for one set of weights to serve both.

## 6. Where each step lives

| Step | Code | Produces |
|---|---|---|
| Base scoring | base layer runner | three scores per nucleotide, per gene |
| Evidence extraction | `features/dense_feature_extractor.py` | nine channels per window |
| Caching | `meta_layer/data/sequence_level_dataset.py`, `shard_packing.py` | one file per gene, optionally packed into shards |
| Training | `examples/meta_layer/shared/01_train_sequence_model.py` | `best.pt`, `config.pt` |
| Loading | `meta_layer/models/loader.py` | the model class, chosen from the saved configuration |
| Evaluation | `splice_engine/eval/` | PR-AUC over every position, operating points, ranking |
| Serving | Lab UI; `meta_layer/inference/variant_runner.py` | genome view; reference against alternate scoring |

## 7. What does not fit this design: M4

M4 asks how a position's use as a splice site *changes* when something is perturbed, currently when an RNA-binding protein is knocked down. Two things break the pattern above.

**The input gains a part.** The perturbed protein has to be an input, described in a way that lets the model handle proteins it never trained on.

**The output is a different quantity.** A probability that a position is a site, the fraction of molecules that use it, and a change in that fraction are three different things. M4 predicts the third, as a shift added to the usage measured in control cells.

Per-position labels are built for a first knockdown dataset. The model is designed and not yet trained; the [M4K-S method page](../meta_layer/methods/07_m4_perturbation_response.md) carries the current counts and status. The M4 pages build this up from one worked example: [the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md), [the knockdown data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md) and [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md).

**Variants are a separate matter.** Scoring a reference sequence against an altered one works today, by running M1-S or M2-S twice. Those models were never trained on variant effects, and for a single-nucleotide change the evidence channels are identical for both versions, so only the sequence and the base scores can differ.

## 8. What this design cannot do

- **It cannot place a novel site precisely from the evidence channels alone.** Most of the channels are measured over windows far wider than the spacing between candidate positions in a gene, so they say which locus is interesting and not which base. This is why the channels are decisive for M2 and add almost nothing for M3. [The measurement](../meta_layer/results/m3_novel.md).
- **It is not tissue-specific.** The tracks are summaries across tissues.
- **It does not pair sites.** Predictions are per position; they do not say which donor joins which acceptor.
- **Scores from different models are not on one calibrated scale.** Each model has its own operating threshold.
- **The package also holds older model classes** from the predecessor project (delta predictors, HyenaDNA encoders). The promoted models do not use them.

## 9. Design decisions, for reference

| Decision | Reason | Cost |
|---|---|---|
| Freeze the base model | any base model can be swapped in; training needs no network with 10,000 bases of context | the base model's own errors cannot be corrected at the source |
| Same three-score output as the base model | evaluation, variant scoring and the UI work unchanged | perturbation response needs a different output |
| Small network, short context | the base model already supplies long context | little capacity for long-range evidence |
| Blend in log space with the base scores | the base model stays a prior; a confident call needs both to agree | the network alone cannot overturn a strong base-model opinion |
| Failed track reads raise an error | a track that could not be fetched must not look like a track of zeros | a network problem stops a run; gaps inside a track are still stored as zero |
| One model per question | the role of junction evidence changes between questions | several checkpoints to maintain |
| Split by chromosome, then remove close sequence relatives | similar genes on both sides of a split inflate results | fewer evaluation genes |
| Score each model at its own threshold | splice sites are rare, so a fixed 0.5 cutoff misleads | thresholds differ between models |
