#!/usr/bin/env python3
"""Out-of-fold isotonic calibration diagnostics for medical IQA scores.

Reads the JSON report produced by ``scripts/eval_medical_iqa.py`` and compares
raw metrics with 5-fold out-of-fold isotonic-calibrated metrics. The calibration
is a diagnostic for score compression, not a new benchmark result and not a
clinical claim.

Usage:
    python scripts/calibrate_scores.py \
        --input results/drimdb_full_eval.json \
        --output results/drimdb_full_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# Allow ``python scripts/calibrate_scores.py`` from the repository root without
# requiring the package to be installed.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_medical_iqa import compute_metrics, mos_to_label  # noqa: E402

SUMMARY_KEYS = (
    "n_samples",
    "srcc",
    "plcc",
    "kendall_tau",
    "mae",
    "rmse",
    "ordinal_accuracy",
    "balanced_accuracy",
    "macro_f1",
    "quadratic_weighted_kappa",
    "good_bad_auc",
    "good_outlier_auc",
    "bad_outlier_auc",
    "prediction_mean",
    "prediction_std",
    "prediction_min",
    "prediction_max",
)


def fit_isotonic(scores: Sequence[float], targets: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a non-decreasing least-squares mapping with pool-adjacent-violators.

    Duplicate scores are averaged before fitting. Returns the increasing unique
    scores and the fitted values at those scores, suitable for ``np.interp``.
    """
    x = np.asarray(scores, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.size == 0 or x.size != y.size:
        raise ValueError("scores and targets must be non-empty and the same length")

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]

    unique_x: List[float] = []
    means: List[float] = []
    counts: List[float] = []
    start = 0
    while start < x_sorted.size:
        end = start
        while end + 1 < x_sorted.size and x_sorted[end + 1] == x_sorted[start]:
            end += 1
        unique_x.append(float(x_sorted[start]))
        means.append(float(np.mean(y_sorted[start : end + 1])))
        counts.append(float(end - start + 1))
        start = end + 1

    values = np.asarray(means, dtype=float)
    weights = np.asarray(counts, dtype=float)
    fitted = np.empty_like(values)

    # Stack entries hold: first unique index, last unique index, weighted sum,
    # total weight for the current non-decreasing block.
    stack: List[List[float]] = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        block_start = index
        block_sum = value * weight
        block_weight = weight
        while stack and (stack[-1][2] / stack[-1][3]) > (block_sum / block_weight):
            previous = stack.pop()
            block_start = int(previous[0])
            block_sum += previous[2]
            block_weight += previous[3]
        stack.append([block_start, index, block_sum, block_weight])

    for block_start, block_end, block_sum, block_weight in stack:
        fitted[int(block_start) : int(block_end) + 1] = block_sum / block_weight

    return np.asarray(unique_x, dtype=float), fitted


def predict_isotonic(
    x_fit: Sequence[float],
    y_fit: Sequence[float],
    scores: Sequence[float],
) -> np.ndarray:
    """Predict with clipped linear interpolation, matching sklearn's clip mode."""
    return np.interp(np.asarray(scores, dtype=float), np.asarray(x_fit), np.asarray(y_fit))


def out_of_fold_isotonic(
    scores: Sequence[float],
    targets: Sequence[float],
    folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Return out-of-fold calibrated scores and the number of folds used."""
    values = np.asarray(scores, dtype=float)
    truth = np.asarray(targets, dtype=float)
    count = values.size
    if count < 2:
        raise ValueError("At least two samples are required for calibration")
    if truth.size != count:
        raise ValueError("scores and targets must be the same length")

    actual_folds = max(2, min(int(folds), count))
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    calibrated = np.empty(count, dtype=float)

    for held_out in np.array_split(order, actual_folds):
        mask = np.ones(count, dtype=bool)
        mask[held_out] = False
        x_fit, y_fit = fit_isotonic(values[mask], truth[mask])
        calibrated[held_out] = predict_isotonic(x_fit, y_fit, values[held_out])

    return calibrated, actual_folds


def _metric_summary(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {key: metrics.get(key) for key in SUMMARY_KEYS}


def _labels_for(scores: Sequence[float]) -> List[str]:
    return [mos_to_label(float(score)) for score in scores]


def calibrate_report(
    report: Dict[str, Any],
    folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare raw and out-of-fold isotonic metrics from an evaluator report."""
    samples = report.get("samples") or []
    if len(samples) < 2:
        raise ValueError("The evaluator report must contain at least two matched samples")

    scores = np.asarray([float(sample["prediction"]) for sample in samples], dtype=float)
    targets = np.asarray([float(sample["ground_truth_mos"]) for sample in samples], dtype=float)
    true_labels = [str(sample["ground_truth_label"]) for sample in samples]
    raw_labels = [str(sample.get("predicted_label") or mos_to_label(float(score))) for sample, score in zip(samples, scores)]

    calibrated, actual_folds = out_of_fold_isotonic(scores, targets, folds=folds, seed=seed)
    calibrated_labels = _labels_for(calibrated)

    raw_metrics = report.get("metrics") or compute_metrics(
        scores.tolist(), targets.tolist(), true_labels, raw_labels
    )
    calibrated_metrics = compute_metrics(
        calibrated.tolist(), targets.tolist(), true_labels, calibrated_labels
    )

    good_bad_mask = np.isin(np.asarray(true_labels), ["Good", "Bad"])
    good_bad: Dict[str, Any] | None = None
    if int(good_bad_mask.sum()) >= 2:
        subset_raw = compute_metrics(
            scores[good_bad_mask].tolist(),
            targets[good_bad_mask].tolist(),
            [label for label, keep in zip(true_labels, good_bad_mask) if keep],
            [label for label, keep in zip(raw_labels, good_bad_mask) if keep],
        )
        subset_calibrated = compute_metrics(
            calibrated[good_bad_mask].tolist(),
            targets[good_bad_mask].tolist(),
            [label for label, keep in zip(true_labels, good_bad_mask) if keep],
            [label for label, keep in zip(calibrated_labels, good_bad_mask) if keep],
        )
        good_bad = {
            "n_samples": int(good_bad_mask.sum()),
            "srcc_raw": subset_raw.get("srcc"),
            "srcc_calibrated": subset_calibrated.get("srcc"),
            "good_bad_auc_raw": subset_raw.get("good_bad_auc"),
            "good_bad_auc_calibrated": subset_calibrated.get("good_bad_auc"),
        }

    return {
        "method": f"{actual_folds}-fold out-of-fold isotonic regression (diagnostic only)",
        "n_samples": int(scores.size),
        "folds": actual_folds,
        "seed": int(seed),
        "raw": _metric_summary(raw_metrics),
        "calibrated_5fold_oof": _metric_summary(calibrated_metrics),
        "good_bad_subset": good_bad,
        "notes": [
            "Isotonic regression is fitted on the ordinal pseudo-MOS derived from DRIMDB classes.",
            "Out-of-fold predictions keep each sample out of its own calibration model.",
            "Calibration is a diagnostic for score compression, not a new benchmark result.",
            "This is not clinical validation.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report raw versus out-of-fold isotonic calibration metrics"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Evaluator JSON report")
    parser.add_argument("--output", "-o", type=Path, help="Write the calibration summary as JSON")
    parser.add_argument("--folds", type=int, default=5, help="Number of folds (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Fold shuffle seed (default: 42)")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}")
        return 1

    with open(args.input, "r", encoding="utf-8") as handle:
        report = json.load(handle)

    try:
        summary = calibrate_report(report, folds=args.folds, seed=args.seed)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    print(json.dumps(summary, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        print(f"\nCalibration summary written to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
