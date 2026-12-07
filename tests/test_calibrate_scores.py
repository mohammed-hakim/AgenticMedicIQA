"""Tests for out-of-fold isotonic score calibration."""

import json
import sys

import numpy as np
import pytest

from scripts.calibrate_scores import (
    calibrate_report,
    fit_isotonic,
    main,
    out_of_fold_isotonic,
    predict_isotonic,
)


def _report(n_samples: int = 20):
    """Build a synthetic evaluator report with a strictly increasing mapping."""
    samples = []
    for index in range(n_samples):
        target = 1.0 + 4.0 * index / (n_samples - 1)
        score = 1.2 + 0.8 * (target - 1.0)
        samples.append(
            {
                "sample_id": f"synthetic_{index:03d}",
                "prediction": score,
                "ground_truth_mos": target,
                "ground_truth_label": (
                    "Good" if target >= 4.0 else "Bad" if target >= 2.0 else "Outlier"
                ),
                "predicted_label": (
                    "Good" if score >= 4.0 else "Bad" if score >= 2.0 else "Outlier"
                ),
            }
        )
    return {"samples": samples}


def test_fit_isotonic_pools_adjacent_violators():
    x_fit, y_fit = fit_isotonic([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])

    assert x_fit.tolist() == [1.0, 2.0, 3.0]
    assert y_fit.tolist() == pytest.approx([2.0, 2.0, 2.0])


def test_fit_isotonic_is_non_decreasing_with_duplicate_scores():
    x_fit, y_fit = fit_isotonic([1.0, 1.0, 2.0, 3.0, 3.0], [5.0, 3.0, 2.0, 4.0, 1.0])

    assert x_fit.tolist() == [1.0, 2.0, 3.0]
    assert np.all(np.diff(y_fit) >= 0)


def test_predict_isotonic_interpolates_and_clips():
    predictions = predict_isotonic([1.0, 3.0], [2.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0])

    assert predictions.tolist() == pytest.approx([2.0, 2.0, 3.0, 4.0, 4.0])


def test_out_of_fold_isotonic_returns_one_prediction_per_sample():
    scores = np.linspace(1.0, 5.0, 12)
    targets = np.linspace(5.0, 1.0, 12)

    calibrated, folds = out_of_fold_isotonic(scores, targets, folds=5, seed=42)

    assert folds == 5
    assert calibrated.shape == scores.shape
    assert np.all(calibrated >= 1.0)
    assert np.all(calibrated <= 5.0)


def test_calibrate_report_keeps_rank_order_for_a_monotonic_mapping():
    summary = calibrate_report(_report(24), folds=5, seed=42)

    assert summary["n_samples"] == 24
    assert summary["folds"] == 5
    assert summary["raw"]["srcc"] == pytest.approx(1.0)
    # Different folds fit slightly different step functions, so out-of-fold
    # predictions can introduce tiny interpolation differences.
    assert summary["calibrated_5fold_oof"]["srcc"] == pytest.approx(1.0, abs=0.01)
    assert summary["good_bad_subset"]["n_samples"] > 0
    assert any("diagnostic" in note for note in summary["notes"])


def test_calibrate_report_rejects_too_few_samples():
    with pytest.raises(ValueError):
        calibrate_report({"samples": [{"prediction": 3.0, "ground_truth_mos": 3.0}]})


def test_main_writes_calibration_summary(tmp_path, monkeypatch):
    report_path = tmp_path / "eval.json"
    output_path = tmp_path / "calibration.json"
    report_path.write_text(json.dumps(_report(12)), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_scores.py",
            "--input",
            str(report_path),
            "--output",
            str(output_path),
            "--folds",
            "3",
        ],
    )

    assert main() == 0
    summary = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["folds"] == 3
    assert "raw" in summary
    assert "calibrated_5fold_oof" in summary
