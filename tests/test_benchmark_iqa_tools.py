"""Tests for scripts/benchmark_iqa_tools.py."""

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_iqa_tools as bench


class FakeMetric:
    """Deterministic stand-in for a pyiqa metric."""

    lower_better = False

    def __call__(self, image_path: str) -> float:
        name = Path(image_path).stem
        if "good" in name:
            return 5.0
        if "bad" in name:
            return 3.0
        return 1.0


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_parse_tools_normalizes_and_deduplicates():
    tools = bench.parse_tools(" BRISQUE, niqe,TOPIQ,topiq_nr, clipiqa+ ")

    assert tools == ["brisque", "niqe", "topiq_nr", "clipiqa+"]


def test_minmax_1_5_maps_orientation():
    scaled = bench.minmax_1_5([-10.0, -5.0, 0.0])

    assert np.allclose(scaled, [1.0, 3.0, 5.0])


def test_binary_auc_perfect_and_reversed():
    labels = ["Good", "Good", "Bad", "Bad"]
    good_scores = [0.9, 0.8, 0.2, 0.1]

    assert bench.binary_auc(labels, good_scores, "Good", "Bad") == 1.0
    assert bench.binary_auc(labels, [-s for s in good_scores], "Good", "Bad") == 0.0


def test_compute_tool_metrics_uses_oriented_scores():
    samples = [
        {"sample_id": "g", "quality_label": "Good", "mos": 5.0},
        {"sample_id": "b", "quality_label": "Bad", "mos": 3.0},
        {"sample_id": "o", "quality_label": "Outlier", "mos": 1.0},
    ]
    records = [
        {
            "sample_id": "g",
            "raw_score": 10.0,
            "oriented_score": 10.0,
            "lower_better": False,
            "elapsed": 0.1,
        },
        {
            "sample_id": "b",
            "raw_score": 5.0,
            "oriented_score": 5.0,
            "lower_better": False,
            "elapsed": 0.1,
        },
        {
            "sample_id": "o",
            "raw_score": 0.0,
            "oriented_score": 0.0,
            "lower_better": False,
            "elapsed": 0.1,
        },
    ]

    metrics = bench.compute_tool_metrics("fake", records, samples)

    assert metrics["n"] == 3
    assert metrics["srcc"] == 1.0
    assert metrics["good_bad_auc"] == 1.0
    assert metrics["good_outlier_auc"] == 1.0
    assert metrics["bad_outlier_auc"] == 1.0
    assert metrics["mae"] == 0.0


def test_stratified_limit_keeps_all_labels():
    samples = [
        {"sample_id": f"g{i}", "quality_label": "Good"}
        for i in range(10)
    ] + [
        {"sample_id": f"b{i}", "quality_label": "Bad"}
        for i in range(10)
    ] + [
        {"sample_id": f"o{i}", "quality_label": "Outlier"}
        for i in range(10)
    ]

    selected = bench._stratified_limit(samples, 9)

    assert len(selected) == 9
    assert {sample["quality_label"] for sample in selected} == {
        "Good",
        "Bad",
        "Outlier",
    }
    assert len({sample["sample_id"] for sample in selected}) == 9


def test_load_samples_joins_ground_truth(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "good.png").write_bytes(b"x")
    (images / "bad.png").write_bytes(b"x")
    manifest = tmp_path / "manifest.jsonl"
    truth = tmp_path / "ground_truth.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "sample_id": "g",
                "image_path": str(images / "good.png"),
                "quality_label": "Good",
            },
            {
                "sample_id": "b",
                "image_path": str(images / "bad.png"),
                "quality_label": "Bad",
            },
        ],
    )
    _write_jsonl(
        truth,
        [
            {"sample_id": "g", "quality_label": "Good", "mos": 5.0},
            {"sample_id": "b", "quality_label": "Bad", "mos": 3.0},
        ],
    )

    samples = bench.load_samples(manifest, truth)

    assert [sample["sample_id"] for sample in samples] == ["g", "b"]
    assert samples[0]["mos"] == 5.0
    assert samples[1]["quality_label"] == "Bad"


def test_run_benchmark_writes_summary_and_cache(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("good", "bad", "outlier"):
        (images / f"{name}.png").write_bytes(b"x")
    manifest = tmp_path / "manifest.jsonl"
    _write_jsonl(
        manifest,
        [
            {
                "sample_id": "g",
                "image_path": str(images / "good.png"),
                "quality_label": "Good",
                "mos": 5.0,
            },
            {
                "sample_id": "b",
                "image_path": str(images / "bad.png"),
                "quality_label": "Bad",
                "mos": 3.0,
            },
            {
                "sample_id": "o",
                "image_path": str(images / "outlier.png"),
                "quality_label": "Outlier",
                "mos": 1.0,
            },
        ],
    )
    output_dir = tmp_path / "out"
    monkeypatch.setattr(bench, "_make_metric", lambda tool, device: FakeMetric())

    parser = bench.build_parser()
    args = parser.parse_args(
        [
            "--manifest",
            str(manifest),
            "--ground-truth",
            str(tmp_path / "missing.jsonl"),
            "--no-prepare",
            "--tools",
            "fake",
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
            "--force",
        ]
    )

    assert bench.run_benchmark(args) == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["tools"][0]["tool"] == "fake"
    assert summary["tools"][0]["n"] == 3
    assert summary["tools"][0]["srcc"] == 1.0
    assert (output_dir / "summary.csv").exists()
    assert (output_dir / "tool_scores.jsonl").exists()
