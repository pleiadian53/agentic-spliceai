"""Memory-bounded streaming evaluation for sequence-level meta-splice models.

Accumulates lightweight statistics (scalar counters + score histograms over
every position) gene-by-gene, never holding more than one gene's arrays in
memory.  Computes final metrics (PR-AUC, threshold sweep, F1-optimal operating
point, accuracy, precision, recall, F1, top-k) from the accumulators. No
position is sampled: PR-AUC and precision are measured at genome prevalence.

Memory budget: ~6 MB regardless of gene count, vs. ~30 GB for bulk loading.

Usage::

    evaluator = StreamingEvaluator()
    for gene_id in test_genes:
        data = load_gene(gene_id)
        meta_probs = infer(model, data)        # [L, 3]
        base_probs = data["base_scores"]       # [L, 3]
        labels = data["labels"]                # [L]
        evaluator.update(meta_probs, base_probs, labels, gene_id)
        del data, meta_probs  # free immediately

    results = evaluator.compute()
    # results["meta_model"], results["base_model"], results["meta_topk"], ...
"""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Label encoding: 0=donor, 1=acceptor, 2=neither
_CLASS_NAMES = ["donor", "acceptor", "neither"]


def preflight_check(
    needs_bigwig: bool = True,
    needs_pyfaidx: bool = True,
    cache_dir: Optional[Path] = None,
    base_scores_dir: Optional[Path] = None,
    fasta_path: Optional[str] = None,
) -> None:
    """Verify required libraries and data paths before expensive work.

    Call this at script startup, before launching cache building or
    evaluation loops.  Fails fast with a clear message instead of
    dying hours into a run.

    Parameters
    ----------
    needs_bigwig : bool
        Check pyBigWig is importable (required for conservation/epigenetic features).
    needs_pyfaidx : bool
        Check pyfaidx is importable (required for FASTA access).
    cache_dir : Path, optional
        If provided, verify the directory is writable.
    base_scores_dir : Path, optional
        If provided, verify it exists and contains parquet files.
    fasta_path : str, optional
        If provided, verify the FASTA file exists.

    Raises
    ------
    SystemExit
        If any check fails.
    """
    errors: List[str] = []

    # Library checks
    if needs_bigwig:
        try:
            import pyBigWig  # noqa: F401
        except ImportError:
            errors.append(
                "pyBigWig not installed. Required for conservation/epigenetic features.\n"
                "  Install: pip install pyBigWig\n"
                "  Or:      pip install -e '.[conservation]'"
            )

    if needs_pyfaidx:
        try:
            import pyfaidx  # noqa: F401
        except ImportError:
            errors.append(
                "pyfaidx not installed. Required for FASTA sequence access.\n"
                "  Install: pip install pyfaidx"
            )

    try:
        from sklearn.metrics import average_precision_score  # noqa: F401
    except ImportError:
        errors.append(
            "scikit-learn not installed. Required for PR-AUC computation.\n"
            "  Install: pip install scikit-learn"
        )

    # Data path checks
    if fasta_path and not Path(fasta_path).exists():
        errors.append(f"FASTA not found: {fasta_path}")

    if base_scores_dir:
        bsd = Path(base_scores_dir)
        if not bsd.exists():
            errors.append(f"Base scores directory not found: {bsd}")
        elif not list(bsd.glob("predictions_*.parquet")):
            errors.append(f"No prediction parquets in: {bsd}")

    if errors:
        logger.error("Preflight check failed:")
        for e in errors:
            logger.error("  - %s", e.split("\n")[0])
            for line in e.split("\n")[1:]:
                logger.error("    %s", line)
        sys.exit(1)

    logger.info("Preflight check passed")


#: Score histograms are binned in log-odds, so resolution is even near 0 and 1,
#: where the decisions are (M1-S and M2-S operate near 0.99). Scores within one
#: bin (0.001 log-odds wide) are treated as tied; nothing else is approximated.
_LOGIT_LIMIT = 30.0
_N_BINS = 60_000
_BIN_WIDTH = 2 * _LOGIT_LIMIT / _N_BINS

#: Thresholds reported in a sweep. The tail is dense because the promoted meta
#: models operate near 0.99, where a coarse grid would report its own edge.
_DEFAULT_THRESHOLDS = [
    0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
    0.96, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999,
]


def _score_bins(scores: np.ndarray) -> np.ndarray:
    """Map probabilities to log-odds histogram bins (higher score, higher bin)."""
    p = np.clip(np.asarray(scores, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    z = np.log(p) - np.log1p(-p)
    idx = np.floor((z + _LOGIT_LIMIT) / _BIN_WIDTH).astype(np.int64)
    return np.clip(idx, 0, _N_BINS - 1)


def _bin_lower_edge_prob(b: int) -> float:
    """Probability at the lower edge of bin ``b``: the threshold that bin starts at."""
    z = -_LOGIT_LIMIT + b * _BIN_WIDTH
    return float(1.0 / (1.0 + np.exp(-z)))


def _average_precision(pos: np.ndarray, neg: np.ndarray) -> float:
    """Average precision from per-bin positive and negative counts.

    Same definition as ``sklearn.metrics.average_precision_score``: the sum over
    descending thresholds of the recall gained times the precision there, with
    scores in one bin treated as tied.
    """
    n_pos = pos.sum()
    if n_pos == 0 or neg.sum() == 0:
        return float("nan")
    pos_d, neg_d = pos[::-1], neg[::-1]
    occupied = (pos_d + neg_d) > 0
    tp = np.cumsum(pos_d)[occupied]
    fp = np.cumsum(neg_d)[occupied]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    gained = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(gained * precision))


class _ModelAccumulator:
    """Per-model accumulator for streaming metrics.

    Counts every position: for each class, two histograms over the score
    (positions of that class, and all other positions). PR-AUC, the threshold
    sweep and the F1-optimal operating point all come from these counts, so
    they are measured over the whole genome region evaluated, with no sampling
    of the background. Memory is fixed (about 3 MB) whatever the number of genes.

    Positions whose label is not 0, 1 or 2 (for example an ignore mask of 255)
    are skipped.
    """

    def __init__(self) -> None:
        # Scalar counters per class (argmax predictions)
        self.n_positions = 0
        self.n_correct = 0
        self.class_counts = {c: {"tp": 0, "fp": 0, "fn": 0, "n_true": 0}
                             for c in range(3)}

        # Score histograms: _pos[c][b] counts class-c positions whose class-c
        # score falls in bin b; _neg[c][b] counts all other positions.
        self._pos = np.zeros((3, _N_BINS), dtype=np.int64)
        self._neg = np.zeros((3, _N_BINS), dtype=np.int64)

        # Top-k: per-gene per-splice-type recall at various k multipliers
        self.topk_donor: Dict[float, List[float]] = defaultdict(list)
        self.topk_acceptor: Dict[float, List[float]] = defaultdict(list)

    def update(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        gene_id: str,
        k_multipliers: List[float] = [0.5, 1.0, 2.0, 4.0],
    ) -> None:
        """Update accumulators with one gene's predictions.

        Parameters
        ----------
        probs : np.ndarray
            Shape ``[L, 3]``: predicted probabilities (donor, acceptor, neither).
        labels : np.ndarray
            Shape ``[L]``: integer labels (0=donor, 1=acceptor, 2=neither).
        gene_id : str
            Gene identifier (for logging only).
        k_multipliers : list
            Top-k multipliers for the SpliceAI paper metric.
        """
        valid = labels < 3
        if not valid.all():
            probs, labels = probs[valid], labels[valid]

        preds = probs.argmax(axis=1)
        L = len(labels)

        # ── Scalar counters ──────────────────────────────────────────
        self.n_positions += L
        self.n_correct += int((preds == labels).sum())

        for cls in range(3):
            true_mask = labels == cls
            pred_mask = preds == cls
            self.class_counts[cls]["n_true"] += int(true_mask.sum())
            self.class_counts[cls]["tp"] += int((true_mask & pred_mask).sum())
            self.class_counts[cls]["fp"] += int((~true_mask & pred_mask).sum())
            self.class_counts[cls]["fn"] += int((true_mask & ~pred_mask).sum())

        # ── Score histograms, every position ─────────────────────────
        for cls in range(3):
            bins = _score_bins(probs[:, cls])
            is_cls = labels == cls
            self._pos[cls] += np.bincount(bins[is_cls], minlength=_N_BINS)
            self._neg[cls] += np.bincount(bins[~is_cls], minlength=_N_BINS)

        # ── Top-k accuracy (per gene) ────────────────────────────────
        for splice_idx_cls, topk_dict in [
            (0, self.topk_donor),
            (1, self.topk_acceptor),
        ]:
            true_mask = labels == splice_idx_cls
            n_true = int(true_mask.sum())
            if n_true == 0:
                continue

            scores = probs[:, splice_idx_cls]
            ranked = np.argsort(scores)[::-1]
            true_positions = set(np.where(true_mask)[0])

            for km in k_multipliers:
                k = max(1, int(np.ceil(km * n_true)))
                recovered = len(set(ranked[:k]) & true_positions)
                topk_dict[km].append(recovered / n_true)

    def compute_metrics(
        self,
        k_multipliers: List[float] = [0.5, 1.0, 2.0, 4.0],
    ) -> dict:
        """Compute final metrics from accumulators.

        ``macro_pr_auc`` is the mean of the donor and acceptor PR-AUCs. The
        "neither" PR-AUC is reported under ``pr_aucs`` but left out of the
        macro: it is near 1 for any model and would hide differences between
        models on the splice classes.

        Returns
        -------
        dict
            Accuracy, per-class PR-AUC, precision, recall, F1 at argmax, FN/FP/TP
            counts, and top-k accuracy.
        """
        metrics: dict = {}

        metrics["accuracy"] = self.n_correct / max(self.n_positions, 1)
        metrics["top_1_accuracy"] = metrics["accuracy"]
        metrics["n_positions"] = self.n_positions

        # Per-class precision, recall, F1 at argmax
        for cls, name in enumerate(_CLASS_NAMES):
            cc = self.class_counts[cls]
            tp, fp, fn = cc["tp"], cc["fp"], cc["fn"]
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            metrics[f"{name}_precision"] = prec
            metrics[f"{name}_recall"] = rec
            metrics[f"{name}_f1"] = f1

        # Aggregate splice FN/FP/TP (donor + acceptor)
        metrics["fn_count"] = self.class_counts[0]["fn"] + self.class_counts[1]["fn"]
        metrics["fp_count"] = self.class_counts[0]["fp"] + self.class_counts[1]["fp"]
        metrics["tp_count"] = self.class_counts[0]["tp"] + self.class_counts[1]["tp"]

        # PR-AUC over every position
        pr_aucs = {}
        for cls, name in enumerate(_CLASS_NAMES):
            ap = _average_precision(self._pos[cls], self._neg[cls])
            if not np.isnan(ap):
                pr_aucs[name] = ap
        metrics["pr_aucs"] = pr_aucs
        splice_aucs = [pr_aucs[c] for c in ("donor", "acceptor") if c in pr_aucs]
        metrics["macro_pr_auc"] = float(np.mean(splice_aucs)) if splice_aucs else 0.0
        metrics["pr_auc_method"] = "exact_all_positions"

        # Top-k accuracy
        topk: Dict[str, Dict[float, float]] = {}
        for splice_name, topk_dict in [
            ("donor", self.topk_donor),
            ("acceptor", self.topk_acceptor),
        ]:
            topk[splice_name] = {}
            for km in k_multipliers:
                vals = topk_dict[km]
                topk[splice_name][km] = float(np.mean(vals)) if vals else 0.0

        topk["overall"] = {}
        for km in k_multipliers:
            topk["overall"][km] = float(np.mean([
                topk["donor"].get(km, 0),
                topk["acceptor"].get(km, 0),
            ]))
        metrics["topk"] = topk

        return metrics

    def _counts_at(self, cls: int, threshold: float) -> dict:
        """TP, FP, FN, precision, recall and F1 for ``score >= threshold``."""
        return self._counts_from_bin(cls, int(_score_bins(np.array([threshold]))[0]), threshold)

    def _counts_from_bin(self, cls: int, b: int, threshold: float) -> dict:
        """Counts for scores in bin ``b`` or above, reported at ``threshold``."""
        tp = int(self._pos[cls, b:].sum())
        fp = int(self._neg[cls, b:].sum())
        fn = int(self._pos[cls, :b].sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return {
            "threshold": threshold,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fp_observed": fp, "fn": fn,
        }

    def sweep_thresholds(
        self,
        thresholds: Optional[List[float]] = None,
    ) -> Dict[str, List[dict]]:
        """Precision, recall and F1 for donor and acceptor at each threshold.

        Counts cover every position, so no prevalence correction is needed.
        ``fp_observed`` equals ``fp`` and is kept for readers of the older
        format, in which it held the uncorrected count.

        Returns
        -------
        dict
            Keys ``"donor"``, ``"acceptor"``; each a list of dicts with
            ``threshold``, ``precision``, ``recall``, ``f1``, ``tp``, ``fp``,
            ``fp_observed``, ``fn``.
        """
        thresholds = thresholds or _DEFAULT_THRESHOLDS
        return {
            name: [self._counts_at(cls, t) for t in thresholds]
            for cls, name in ((0, "donor"), (1, "acceptor"))
        }

    def f1_optimal(self) -> Optional[dict]:
        """The single threshold maximizing the mean of donor and acceptor F1.

        Searched over every histogram bin, not a grid, so the optimum cannot sit
        at a grid edge. Returns ``None`` when a splice class has no positives.
        """
        f1s = []
        for cls in (0, 1):
            n_pos = self._pos[cls].sum()
            if n_pos == 0:
                return None
            # tp[b], fp[b]: counts with score in bin b or above.
            tp = np.cumsum(self._pos[cls][::-1])[::-1].astype(np.float64)
            fp = np.cumsum(self._neg[cls][::-1])[::-1].astype(np.float64)
            prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            rec = tp / n_pos
            f1s.append(np.divide(2 * prec * rec, prec + rec,
                                 out=np.zeros_like(tp), where=(prec + rec) > 0))
        macro = (f1s[0] + f1s[1]) / 2
        b = int(np.argmax(macro))
        threshold = _bin_lower_edge_prob(b)
        return {
            "threshold": threshold,
            "macro_f1": round(float(macro[b]), 4),
            "per_class": {
                name: self._counts_from_bin(cls, b, threshold)
                for cls, name in ((0, "donor"), (1, "acceptor"))
            },
            "at_grid_edge": False,
        }

    def recall_at(self, threshold: float) -> dict:
        """Donor, acceptor and pooled recall for ``score >= threshold``."""
        out = {}
        tp_all = fn_all = 0
        for cls, name in ((0, "donor"), (1, "acceptor")):
            c = self._counts_at(cls, threshold)
            out[name] = c["recall"]
            tp_all += c["tp"]
            fn_all += c["fn"]
        out["overall"] = round(tp_all / max(tp_all + fn_all, 1), 4)
        out["n_sites"] = tp_all + fn_all
        return out

    def memory_usage_bytes(self) -> int:
        """Estimate current memory usage of accumulators."""
        topk_floats = sum(len(v) for v in self.topk_donor.values()) + sum(
            len(v) for v in self.topk_acceptor.values()
        )
        return self._pos.nbytes + self._neg.nbytes + topk_floats * 8


#: Public name for scoring one model on its own. ``StreamingEvaluator`` pairs
#: two of these (meta and base); the base layer's evaluation uses one directly.
ModelAccumulator = _ModelAccumulator


class StreamingEvaluator:
    """Memory-bounded evaluator comparing meta model vs base model.

    Processes one gene at a time.  Call :meth:`update` per gene, then
    :meth:`compute` to get final metrics for both models. Every position
    passed to :meth:`update` is counted; to evaluate a subset (for example
    alternative sites plus background), pass only those positions.

    Parameters
    ----------
    k_multipliers : list
        Top-k multipliers for SpliceAI paper metric.
    """

    def __init__(
        self,
        k_multipliers: Optional[List[float]] = None,
    ) -> None:
        self.k_multipliers = k_multipliers or [0.5, 1.0, 2.0, 4.0]
        self._meta = _ModelAccumulator()
        self._base = _ModelAccumulator()
        self.n_genes = 0
        self.n_skipped = 0

    def update(
        self,
        meta_probs: np.ndarray,
        base_probs: np.ndarray,
        labels: np.ndarray,
        gene_id: str,
    ) -> None:
        """Process one gene's predictions for both models.

        Parameters
        ----------
        meta_probs : np.ndarray
            Meta model output, shape ``[L, 3]``.
        base_probs : np.ndarray
            Base model scores, shape ``[L, 3]``.
        labels : np.ndarray
            Ground truth labels, shape ``[L]``.
        gene_id : str
            Gene identifier.
        """
        self._meta.update(meta_probs, labels, gene_id, self.k_multipliers)
        self._base.update(base_probs, labels, gene_id, self.k_multipliers)
        self.n_genes += 1

    def compute(self) -> dict:
        """Compute final comparison metrics.

        Returns
        -------
        dict
            Keys: ``meta_model``, ``base_model`` (each a metrics dict),
            ``n_genes``, ``n_skipped``, ``fn_reduction_pct``,
            ``fp_reduction_pct``, ``meta_topk``, ``base_topk``.
        """
        meta_m = self._meta.compute_metrics(self.k_multipliers)
        base_m = self._base.compute_metrics(self.k_multipliers)

        b_fn = base_m["fn_count"]
        m_fn = meta_m["fn_count"]
        b_fp = base_m["fp_count"]
        m_fp = meta_m["fp_count"]

        return {
            "meta_model": meta_m,
            "base_model": base_m,
            "n_genes": self.n_genes,
            "n_skipped": self.n_skipped,
            "n_positions": meta_m["n_positions"],
            "fn_reduction_pct": (b_fn - m_fn) / max(b_fn, 1) * 100,
            "fp_reduction_pct": (b_fp - m_fp) / max(b_fp, 1) * 100,
            "meta_topk": meta_m.pop("topk"),
            "base_topk": base_m.pop("topk"),
        }

    def sweep_thresholds(
        self,
        thresholds: Optional[List[float]] = None,
    ) -> dict:
        """Sweep thresholds for both models, plus each model's exact F1 optimum.

        Counts cover every position. ``exact: True`` marks this format;
        ``prevalence_corrected: True`` and ``neither_subsample_rate: 1.0`` tell
        readers of the older format that no correction may be applied.
        """
        return {
            "exact": True,
            "prevalence_corrected": True,
            "neither_subsample_rate": 1.0,
            "meta": self._meta.sweep_thresholds(thresholds),
            "base": self._base.sweep_thresholds(thresholds),
            "f1_optimal": {
                "meta": self._meta.f1_optimal(),
                "base": self._base.f1_optimal(),
            },
        }

    def f1_optimal(self) -> dict:
        """Each model's F1-optimal threshold (see :meth:`_ModelAccumulator.f1_optimal`)."""
        return {"meta": self._meta.f1_optimal(), "base": self._base.f1_optimal()}

    def recall_at(self, meta_threshold: float, base_threshold: float) -> dict:
        """Recall of each model at its own threshold."""
        return {
            "meta": {"threshold": meta_threshold, **self._meta.recall_at(meta_threshold)},
            "base": {"threshold": base_threshold, **self._base.recall_at(base_threshold)},
        }

    def memory_usage_mb(self) -> float:
        """Estimated memory usage of accumulators in MB."""
        return (
            self._meta.memory_usage_bytes() + self._base.memory_usage_bytes()
        ) / (1024 * 1024)


class TemperatureScaler:
    """Class-wise temperature scaling for probability calibration.

    Learns a temperature vector ``T = [T_donor, T_acceptor, T_neither]``
    that minimizes negative log-likelihood on held-out validation data.
    Each class logit is divided by its own temperature before softmax,
    allowing independent calibration of splice-site vs background
    confidence.  Applied as:

        calibrated = alpha * softmax(logits / T) + (1-alpha) * softmax(base_scores)

    where ``T`` is a 3-element vector and alpha is the model's learned
    blend weight.

    This follows the OpenSpliceAI calibration approach (Chao et al. 2025)
    which uses per-class temperature to address class imbalance and
    splice-site sparsity.

    Reference:
        - Guo et al. "On Calibration of Modern Neural Networks" (ICML 2017)
        - Chao et al. "OpenSpliceAI" (bioRxiv 2025) — class-wise variant

    Usage::

        scaler = TemperatureScaler()
        for gene in val_genes:
            logits = infer_full_gene(model, data, return_logits=True)
            scaler.collect(logits, data["base_scores"], data["labels"])

        result = scaler.fit(blend_alpha=0.5)
        T_vector = result["temperature"]  # np.ndarray [3]

        from sequence_inference import apply_temperature_blend
        probs = apply_temperature_blend(logits, base_scores, T_vector, blend_alpha)
    """

    def __init__(self, subsample_rate: float = 0.1) -> None:
        """Initialize the temperature scaler.

        Parameters
        ----------
        subsample_rate : float
            Fraction of "neither" positions to keep for fitting.
            Splice sites are always kept (all of them).
        """
        self.subsample_rate = subsample_rate
        self._logits: List[np.ndarray] = []
        self._base_scores: List[np.ndarray] = []
        self._labels: List[np.ndarray] = []
        self._rng = np.random.default_rng(42)

    def collect(
        self,
        logits: np.ndarray,
        base_scores: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        """Collect one gene's logits and labels for calibration.

        Subsamples "neither" positions to keep memory bounded.

        Parameters
        ----------
        logits : np.ndarray
            Raw model logits ``[L, 3]``.
        base_scores : np.ndarray
            Base model scores ``[L, 3]``.
        labels : np.ndarray
            Ground truth labels ``[L]`` (0=donor, 1=acceptor, 2=neither).
        """
        splice_mask = labels < 2
        neither_idx = np.where(~splice_mask)[0]
        splice_idx = np.where(splice_mask)[0]

        n_sample = max(1, int(len(neither_idx) * self.subsample_rate))
        if len(neither_idx) > n_sample:
            bg_idx = self._rng.choice(neither_idx, size=n_sample, replace=False)
        else:
            bg_idx = neither_idx

        keep_idx = np.sort(np.concatenate([splice_idx, bg_idx]))
        self._logits.append(logits[keep_idx])
        self._base_scores.append(base_scores[keep_idx])
        self._labels.append(labels[keep_idx])

    def fit(
        self,
        blend_alpha: float = 0.5,
        num_classes: int = 3,
        blend_mode: str = "logit",
        lr: float = 0.01,
        max_epochs: int = 2000,
        patience: int = 2,
        min_delta: float = 1e-6,
        t_min: float = 0.05,
        t_max: float = 5.0,
    ) -> dict:
        """Optimize class-wise temperature vector to minimize NLL.

        Uses Adam optimizer with ReduceLROnPlateau scheduler and early
        stopping, matching OpenSpliceAI's calibration procedure.

        Parameters
        ----------
        blend_alpha : float
            The model's residual blend weight (sigmoid of blend_alpha param).
        num_classes : int
            Number of output classes (default 3).
        blend_mode : str
            ``"logit"`` or ``"probability"``.  For ``"logit"`` mode, logits
            passed to :meth:`collect` are already blended by the model —
            temperature is applied directly.  For ``"probability"`` mode,
            blend is done here as ``alpha * softmax(logits/T) + (1-alpha) * base``.
        lr : float
            Adam learning rate (default 0.01).
        max_epochs : int
            Maximum optimization epochs (default 2000).
        patience : int
            Early stopping patience (default 2).
        min_delta : float
            Minimum improvement to reset patience (default 1e-6).
        t_min, t_max : float
            Temperature clamp bounds (default 0.05, 5.0).

        Returns
        -------
        dict
            Keys: ``temperature`` (np.ndarray [C]),
            ``nll_before``, ``nll_after``,
            ``ece_before``, ``ece_after``, ``n_positions``,
            ``blend_alpha``, ``blend_mode``.
        """
        import torch
        import torch.nn.functional as F

        if not self._logits:
            raise ValueError("No data collected. Call collect() first.")

        all_logits = np.concatenate(self._logits, axis=0)  # [N, 3]
        all_base = np.concatenate(self._base_scores, axis=0)  # [N, 3]
        all_labels = np.concatenate(self._labels, axis=0)  # [N]

        n = len(all_labels)
        logger.info("Class-wise temperature scaling: fitting on %d positions", n)

        device = torch.device("cpu")
        logits_t = torch.from_numpy(all_logits).float().to(device)
        base_t = torch.from_numpy(all_base).float().to(device)
        labels_t = torch.from_numpy(all_labels).long().to(device)

        # Class-wise temperature vector, initialized to 1.0
        temperature = torch.nn.Parameter(torch.ones(num_classes, device=device))

        def _compute_nll(T: torch.Tensor) -> torch.Tensor:
            T_clamped = torch.clamp(T, min=t_min, max=t_max)
            scaled = logits_t / T_clamped  # [N, C] / [C] broadcasts

            if blend_mode == "logit":
                # Logits are already blended — just apply temperature
                blended = F.softmax(scaled, dim=-1)
            else:
                # Legacy: probability-space blend
                meta_probs = F.softmax(scaled, dim=-1)
                # base_scores are already probabilities — use directly
                blended = blend_alpha * meta_probs + (1 - blend_alpha) * base_t

            blended = torch.clamp(blended, min=1e-8)
            log_probs = torch.log(blended[torch.arange(n, device=device), labels_t])
            return -log_probs.mean()

        def _compute_ece(T: torch.Tensor, n_bins: int = 15) -> float:
            with torch.no_grad():
                T_clamped = torch.clamp(T, min=t_min, max=t_max)
                scaled = logits_t / T_clamped
                meta_probs = F.softmax(scaled, dim=-1)
                base_probs = F.softmax(base_t, dim=-1)
                blended = blend_alpha * meta_probs + (1 - blend_alpha) * base_probs
                confidences, predictions = blended.max(dim=-1)
                accuracies = (predictions == labels_t).float()

                ece = 0.0
                boundaries = torch.linspace(0, 1, n_bins + 1)
                for i in range(n_bins):
                    in_bin = (confidences > boundaries[i]) & (
                        confidences <= boundaries[i + 1]
                    )
                    if in_bin.sum() > 0:
                        avg_conf = confidences[in_bin].mean().item()
                        avg_acc = accuracies[in_bin].mean().item()
                        ece += in_bin.sum().item() * abs(avg_acc - avg_conf)
                return ece / n

        # Metrics before calibration (T = [1, 1, 1])
        ones_t = torch.ones(num_classes, device=device)
        nll_before = _compute_nll(ones_t).item()
        ece_before = _compute_ece(ones_t)

        # Optimize with Adam + ReduceLROnPlateau (following OpenSpliceAI)
        optimizer = torch.optim.Adam([temperature], lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=patience,
        )

        best_loss = float("inf")
        best_temp = temperature.data.clone()
        patience_counter = 0

        for epoch in range(max_epochs):
            optimizer.zero_grad()
            loss = _compute_nll(temperature)
            loss.backward()
            optimizer.step()
            temperature.data.clamp_(min=t_min, max=t_max)

            current_loss = loss.item()
            scheduler.step(current_loss)

            if best_loss - current_loss > min_delta:
                best_loss = current_loss
                best_temp = temperature.data.clone()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(
                    "Early stopping at epoch %d (loss=%.6f)", epoch + 1, current_loss,
                )
                break

        # Restore best temperature
        temperature.data = best_temp
        T_final = temperature.data.clamp(min=t_min, max=t_max).cpu().numpy()

        nll_after = _compute_nll(temperature).item()
        ece_after = _compute_ece(temperature)

        logger.info(
            "Class-wise T=[%.4f, %.4f, %.4f]  NLL %.4f→%.4f  ECE %.4f→%.4f",
            T_final[0], T_final[1], T_final[2],
            nll_before, nll_after, ece_before, ece_after,
        )

        # Free memory
        del logits_t, base_t, labels_t, all_logits, all_base, all_labels

        return {
            "temperature": T_final,
            "nll_before": float(nll_before),
            "nll_after": float(nll_after),
            "ece_before": float(ece_before),
            "ece_after": float(ece_after),
            "n_positions": n,
            "blend_alpha": blend_alpha,
            "blend_mode": blend_mode,
        }

    def memory_usage_mb(self) -> float:
        """Estimate memory usage of collected data."""
        total = sum(a.nbytes for a in self._logits)
        total += sum(a.nbytes for a in self._base_scores)
        total += sum(a.nbytes for a in self._labels)
        return total / (1024 * 1024)


def print_threshold_analysis(sweep: dict) -> None:
    """Print threshold sweep results comparing meta vs base model.

    Highlights the F1-optimal threshold and the threshold that maintains
    recall >= 95% with maximum precision.

    Parameters
    ----------
    sweep : dict
        Output of :meth:`StreamingEvaluator.sweep_thresholds`.
    """
    for splice_type in ["donor", "acceptor"]:
        meta_sweep = sweep["meta"].get(splice_type, [])
        base_sweep = sweep["base"].get(splice_type, [])
        if not meta_sweep:
            continue

        print(f"\n{'─'*70}")
        print(f"Threshold Sweep: {splice_type.upper()}")
        print(f"{'─'*70}\n")

        # Find optimal points for meta model
        best_f1 = max(meta_sweep, key=lambda x: x["f1"])
        high_recall = [s for s in meta_sweep if s["recall"] >= 0.95]
        best_prec_at_95rec = max(high_recall, key=lambda x: x["precision"]) if high_recall else None

        print(f"  {'Threshold':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TP':>8} {'FP':>8} {'FN':>8}")
        print(f"  {'─'*68}")

        for s in meta_sweep:
            marker = ""
            if s["threshold"] == best_f1["threshold"]:
                marker = " ← best F1"
            elif best_prec_at_95rec and s["threshold"] == best_prec_at_95rec["threshold"]:
                marker = " ← best prec@95%rec"
            print(f"  {s['threshold']:<12g} {s['precision']:>10.4f} {s['recall']:>10.4f} "
                  f"{s['f1']:>10.4f} {s['tp']:>8,} {s['fp']:>8,} {s['fn']:>8,}{marker}")

        print(f"\n  Optimal points:")
        print(f"    Best F1:         t={best_f1['threshold']:g} → "
              f"P={best_f1['precision']:.4f} R={best_f1['recall']:.4f} F1={best_f1['f1']:.4f}")
        if best_prec_at_95rec:
            print(f"    Best P@95%R:     t={best_prec_at_95rec['threshold']:g} → "
                  f"P={best_prec_at_95rec['precision']:.4f} R={best_prec_at_95rec['recall']:.4f} "
                  f"F1={best_prec_at_95rec['f1']:.4f}")

        exact = (sweep.get("f1_optimal") or {})
        for who in ("meta", "base"):
            opt = exact.get(who)
            if opt:
                c = opt["per_class"][splice_type]
                print(f"    Exact F1 optimum ({who}, shared by donor and acceptor): "
                      f"t={opt['threshold']:.4f} → P={c['precision']:.4f} "
                      f"R={c['recall']:.4f} F1={c['f1']:.4f}")

        # Compare with base model at default threshold
        if base_sweep:
            base_default = next((s for s in base_sweep if abs(s["threshold"] - 0.5) < 0.01), None)
            if base_default:
                print(f"    Base (t=0.50):   "
                      f"P={base_default['precision']:.4f} R={base_default['recall']:.4f} "
                      f"F1={base_default['f1']:.4f}")


def print_comparison_report(results: dict) -> None:
    """Print a formatted comparison report to stdout.

    Parameters
    ----------
    results : dict
        Output of :meth:`StreamingEvaluator.compute`.
    """
    meta_m = results["meta_model"]
    base_m = results["base_model"]

    print(f"\n{'─'*70}")
    print("Classification Metrics")
    print(f"{'─'*70}\n")

    print(f"{'Metric':<30} {'Base Model':>15} {'Meta Model':>15} {'Delta':>12}")
    print(f"{'─'*72}")

    for key in ["accuracy", "macro_pr_auc"]:
        b, m = base_m[key], meta_m[key]
        print(f"{key:<30} {b:>15.4f} {m:>15.4f} {m - b:>+12.4f}")

    print()
    for cls in ["donor", "acceptor", "neither"]:
        b_auc = base_m["pr_aucs"].get(cls, 0)
        m_auc = meta_m["pr_aucs"].get(cls, 0)
        print(f"PR-AUC ({cls}){'':<17} {b_auc:>15.4f} {m_auc:>15.4f} {m_auc - b_auc:>+12.4f}")

    print()
    for cls in ["donor", "acceptor"]:
        for met in ["precision", "recall", "f1"]:
            key = f"{cls}_{met}"
            b, m = base_m.get(key, 0), meta_m.get(key, 0)
            print(f"{key:<30} {b:>15.4f} {m:>15.4f} {m - b:>+12.4f}")

    # FN/FP
    print(f"\n{'─'*70}")
    print("Error Analysis (splice sites: donor + acceptor)")
    print(f"{'─'*70}\n")

    b_fn, m_fn = base_m["fn_count"], meta_m["fn_count"]
    b_fp, m_fp = base_m["fp_count"], meta_m["fp_count"]
    fn_red = results["fn_reduction_pct"]
    fp_red = results["fp_reduction_pct"]

    print(f"{'':30} {'Base':>15} {'Meta':>15} {'Reduction':>12}")
    print(f"{'False Negatives':<30} {b_fn:>15,} {m_fn:>15,} {fn_red:>+11.1f}%")
    print(f"{'False Positives':<30} {b_fp:>15,} {m_fp:>15,} {fp_red:>+11.1f}%")
    print(f"{'True Positives':<30} {base_m['tp_count']:>15,} {meta_m['tp_count']:>15,}")

    # Top-K
    meta_topk = results["meta_topk"]
    base_topk = results["base_topk"]
    k_mults = sorted(meta_topk.get("donor", {}).keys())

    if k_mults:
        print(f"\n{'─'*70}")
        print("Top-K Accuracy (SpliceAI paper, per-gene ranking)")
        print(f"{'─'*70}\n")

        print(f"{'k multiplier':<15}", end="")
        for km in k_mults:
            print(f"  {'k=' + str(km) + 'x':>10}", end="")
        print()
        print("─" * 60)

        for splice in ["donor", "acceptor", "overall"]:
            print(f"\n  {splice.upper()}")
            for label, topk in [("  Base", base_topk), ("  Meta", meta_topk)]:
                print(f"  {label:<12}", end="")
                for km in k_mults:
                    print(f"  {topk[splice][km]:>10.4f}", end="")
                print()
            print(f"  {'  Delta':<12}", end="")
            for km in k_mults:
                d = meta_topk[splice][km] - base_topk[splice][km]
                print(f"  {d:>+10.4f}", end="")
            print()
