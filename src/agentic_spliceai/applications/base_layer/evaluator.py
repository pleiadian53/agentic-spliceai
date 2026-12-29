"""Application-level evaluation for base-layer predictors.

Packaged version of ``examples/base_layer/03_prediction_with_evaluation.py``.
Runs a registered predictor and compares the per-nucleotide scores against
MANE / Ensembl splice-site annotations.

Reuses existing evaluation primitives from
``splice_engine.base_layer.prediction.evaluation`` — this module only
orchestrates and records results (with optional wandb tracking).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import polars as pl

from .protocol import BasePredictor, PredictionResult
from .registry import get_predictor
from .runner import run_prediction

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result from a base-predictor evaluation run."""

    predictor_name: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    prediction_result: Optional[PredictionResult] = None
    runtime_seconds: float = 0.0
    output_dir: Optional[Path] = None
    tracking_run_id: Optional[str] = None
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None


def evaluate_predictor(
    *,
    predictor_name: str,
    genes: Optional[List[str]] = None,
    chromosomes: Optional[List[str]] = None,
    threshold: float = 0.5,
    output_dir: Optional[Path] = None,
    track: bool = False,
    tracking_project: Optional[str] = None,
    tracking_tags: Optional[List[str]] = None,
    verbosity: int = 1,
    predictor: Optional[BasePredictor] = None,
) -> EvaluationResult:
    """Run prediction + evaluation against annotated splice sites.

    Parameters
    ----------
    predictor_name
        Registered predictor name. Ignored when ``predictor`` is passed.
    genes, chromosomes
        Exactly one must be provided — see :func:`run_prediction`.
    threshold
        Splice-site probability threshold.
    output_dir
        Where to write metrics JSON, predictions parquet, and run manifest.
    track
        When ``True``, log metrics + artifacts to Weights & Biases.
        Falls back silently when ``wandb`` is unavailable.
    tracking_project
        W&B project name. Defaults to ``$WANDB_PROJECT`` or
        ``"agentic-spliceai-base-layer"``.
    tracking_tags
        Optional list of tags (e.g., ``["chr21", "baseline"]``).
    verbosity
        0 = silent, 1 = progress, 2 = debug.
    predictor
        Pre-instantiated predictor (skip registry lookup).
    """
    import time

    if predictor is None:
        predictor = get_predictor(predictor_name)
    predictor_name = predictor.name

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tracker = None
    if track:
        from . import tracking

        tracker = tracking.start_run(
            predictor=predictor,
            genes=genes,
            chromosomes=chromosomes,
            threshold=threshold,
            project=tracking_project,
            tags=tracking_tags,
        )

    try:
        pred_result = run_prediction(
            predictor_name=predictor_name,
            genes=genes,
            chromosomes=chromosomes,
            threshold=threshold,
            output_dir=output_dir,
            verbosity=verbosity,
            predictor=predictor,
        )

        if not pred_result.success:
            raise RuntimeError(
                f"Prediction failed for {predictor_name}: {pred_result.error}"
            )

        metrics = _compute_metrics(
            pred_result=pred_result,
            predictor=predictor,
            genes=genes,
            chromosomes=chromosomes,
            threshold=threshold,
            verbosity=verbosity,
        )

        if output_dir is not None:
            _persist_metrics(metrics, output_dir=output_dir)

        if tracker is not None:
            tracker.log_metrics(metrics)
            if output_dir is not None:
                tracker.log_artifact(
                    output_dir / "predictions.parquet",
                    artifact_type="predictions",
                )

        runtime = time.time() - t0
        if verbosity >= 1:
            _print_summary(metrics, runtime=runtime, predictor_name=predictor_name)

        return EvaluationResult(
            predictor_name=predictor_name,
            metrics=metrics,
            prediction_result=pred_result,
            runtime_seconds=runtime,
            output_dir=output_dir,
            tracking_run_id=(tracker.run_id if tracker is not None else None),
        )

    except Exception as exc:
        runtime = time.time() - t0
        logger.exception("Evaluation failed: %s", exc)
        return EvaluationResult(
            predictor_name=predictor_name,
            metrics={},
            prediction_result=None,
            runtime_seconds=runtime,
            output_dir=output_dir,
            error=str(exc),
        )
    finally:
        if tracker is not None:
            tracker.finish()


# ---------------------------------------------------------------------------
# Internals — reuse existing library utilities.
# ---------------------------------------------------------------------------


def _compute_metrics(
    *,
    pred_result: PredictionResult,
    predictor: BasePredictor,
    genes: Optional[List[str]],
    chromosomes: Optional[List[str]],
    threshold: float,
    verbosity: int,
) -> Dict[str, Any]:
    """Compute evaluation metrics by joining predictions against annotations.

    Uses existing library primitives from ``splice_engine.base_layer``.
    """
    from agentic_spliceai.splice_engine.base_layer.data.preparation import (
        prepare_splice_site_annotations,
    )
    from agentic_spliceai.splice_engine.base_layer.prediction.evaluation import (
        evaluate_splice_site_predictions,
    )

    if verbosity >= 1:
        logger.info(
            "Preparing splice-site annotations (build=%s, source=%s)...",
            predictor.training_build, predictor.annotation_source,
        )

    # target_genes is a hint for which annotations to load. When running
    # chromosomes, we rely on the predictor's processed_genes.
    target_genes = list(genes) if genes else sorted(pred_result.processed_genes)

    # Resolve the annotation cache directory from the predictor's OWN declared
    # build/annotation_source rather than a settings.yaml lookup, so predictors
    # registered only via predictors.yaml (no base_models entry) also evaluate.
    from agentic_spliceai.splice_engine.resources.model_resources import ModelResources

    annotations_dir = ModelResources(
        model_name=predictor.name,
        build=predictor.training_build,
        annotation_source=predictor.annotation_source,
    ).get_annotations_dir()

    # prepare_splice_site_annotations returns a result dict, not a DataFrame.
    annotations_result = prepare_splice_site_annotations(
        output_dir=str(annotations_dir),
        genes=target_genes,
        build=predictor.training_build,
        annotation_source=predictor.annotation_source,
        verbosity=0,
    )
    annotations_df = annotations_result.get("splice_sites_df")
    if annotations_df is None or annotations_df.height == 0:
        logger.warning(
            "No annotated splice sites found for %d target gene(s); "
            "metrics will be empty.", len(target_genes),
        )
        return {"predictor": predictor.name, "threshold": threshold}

    if verbosity >= 1:
        logger.info(
            "Evaluating %d predicted positions against %d annotated sites...",
            pred_result.positions.height, annotations_df.height,
        )

    # evaluate_splice_site_predictions consumes the per-gene dict emitted by
    # predict_splice_sites_for_genes(output_format='dict'), keyed by gene_id to
    # match the annotation table — not a long-format DataFrame.
    predictions = _positions_df_to_gene_dict(pred_result.positions)

    _error_df, positions_df, pr_metrics = evaluate_splice_site_predictions(
        predictions=predictions,
        annotations_df=annotations_df,
        threshold=threshold,
        collect_tn=False,
        verbosity=0,
        return_pr_metrics=True,
    )

    metrics = _summarize_positions(positions_df)
    metrics.update(pr_metrics)
    metrics["predictor"] = predictor.name
    metrics["training_build"] = predictor.training_build
    metrics["annotation_source"] = predictor.annotation_source
    metrics["threshold"] = threshold
    metrics["n_positions"] = int(pred_result.positions.height)
    metrics["n_processed_genes"] = len(pred_result.processed_genes)
    metrics["n_missing_genes"] = len(pred_result.missing_genes)
    if chromosomes is not None:
        metrics["chromosomes"] = sorted({str(c) for c in chromosomes})
    return metrics


def _positions_df_to_gene_dict(positions_df: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """Adapt long-format predictions to the per-gene dict the evaluator wants.

    Keyed by ``gene_id`` because that is what the annotation table joins on;
    ``strand`` is carried through because the evaluator needs it and it is not
    recoverable from the positions alone. Positions are sorted ascending, since
    minus-strand predictors emit them in descending genomic order.
    """
    if positions_df is None or positions_df.height == 0:
        return {}

    key = "gene_id" if "gene_id" in positions_df.columns else "gene"
    predictions: dict[str, dict[str, Any]] = {}

    for (gene_id,), gene_df in positions_df.group_by([key], maintain_order=True):
        gene_df = gene_df.sort("position")
        entry: dict[str, Any] = {
            "positions": gene_df["position"].to_list(),
            "donor_prob": gene_df["donor_prob"].to_list(),
            "acceptor_prob": gene_df["acceptor_prob"].to_list(),
        }
        if "neither_prob" in gene_df.columns:
            entry["neither_prob"] = gene_df["neither_prob"].to_list()
        for col, name in (("chrom", "chrom"), ("strand", "strand"), ("gene", "gene_name")):
            if col in gene_df.columns:
                entry[name] = gene_df[col][0]
        predictions[str(gene_id)] = entry

    return predictions


def _summarize_positions(positions_df: pl.DataFrame) -> dict[str, Any]:
    """Reduce classified positions to headline counts and rates.

    Reported at the caller's threshold. Splice sites are a small fraction of
    positions, so precision/recall/F1 are the meaningful summary — accuracy
    would be ~1.0 for any model and is deliberately not reported.
    """
    if positions_df is None or positions_df.height == 0:
        return {"n_tp": 0, "n_fp": 0, "n_fn": 0}

    pred_types = positions_df["pred_type"].to_list()
    tp = pred_types.count("TP")
    fp = pred_types.count("FP")
    fn = pred_types.count("FN")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    metrics: dict[str, Any] = {
        "n_tp": tp, "n_fp": fp, "n_fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }

    # Per-site-type breakdown — donors and acceptors fail differently.
    if "splice_type" in positions_df.columns:
        for site_type in ("donor", "acceptor"):
            sub = positions_df.filter(pl.col("splice_type") == site_type)
            if sub.height == 0:
                continue
            types = sub["pred_type"].to_list()
            s_tp, s_fp, s_fn = types.count("TP"), types.count("FP"), types.count("FN")
            metrics[f"{site_type}_n_tp"] = s_tp
            metrics[f"{site_type}_n_fp"] = s_fp
            metrics[f"{site_type}_n_fn"] = s_fn
            metrics[f"{site_type}_recall"] = round(
                s_tp / (s_tp + s_fn) if (s_tp + s_fn) else 0.0, 6
            )

    return metrics


def _persist_metrics(metrics: Dict[str, Any], *, output_dir: Path) -> None:
    metrics_path = output_dir / "eval_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    logger.info("Wrote evaluation metrics to %s", metrics_path)


def _print_summary(metrics: Dict[str, Any], *, runtime: float, predictor_name: str) -> None:
    print()
    print("=" * 70)
    print(f"Evaluation summary — predictor={predictor_name}")
    print("=" * 70)
    for key in (
        "n_positions", "n_processed_genes", "n_missing_genes",
        "precision", "recall", "f1", "accuracy",
        "n_scored_positions", "donor_pr_auc", "acceptor_pr_auc", "macro_pr_auc",
        "top_k_accuracy", "f1_optimal_threshold", "f1_optimal_macro_f1",
    ):
        if key in metrics:
            val = metrics[key]
            if isinstance(val, float):
                print(f"  {key:>22}: {val:.4f}")
            else:
                print(f"  {key:>22}: {val}")
    print(f"  {'runtime_seconds':>22}: {runtime:.2f}")
    print("=" * 70)
    print()
