#!/usr/bin/env python3
"""
Benchmark individual IQA tools on DRIMDB.

This script bypasses the Planner/Executor/Summarizer loop and runs one
no-reference IQA metric at a time over the DRIMDB manifest. It is intended for
tool selection, not for clinical validation.

The bundled pyiqa metrics were developed or calibrated on natural images. There
is no medical-specific metric bundled with pyiqa; the ``medical_adjacent``
preset contains general-purpose semantic NR metrics that are sometimes used as
baselines on medical images. It is not a medical calibration.

Rank metrics (SRCC, PLCC, Kendall tau, AUC) use the direction-corrected raw
tool output. MAE and RMSE use a per-tool min-max mapping to the [1, 5]
pseudo-MOS scale; that mapping is dataset-level and descriptive only. For
tools with a known 5-parameter logistic calibration, the agent pipeline's
``tool_mean`` path remains the reference implementation.

Usage:
    python scripts/benchmark_iqa_tools.py --preset lightweight
    python scripts/benchmark_iqa_tools.py --tools BRISQUE,NIQE,CLIPIQA,TOPIQ_NR
    python scripts/benchmark_iqa_tools.py --preset best --max-samples 30
    python scripts/benchmark_iqa_tools.py --list-presets

Outputs (default ``results/drimdb_tool_benchmark/``):
    tool_scores.jsonl   per-tool, per-image scores (resumable cache)
    summary.json        metrics and configuration
    summary.csv         one row per tool
    tool_errors.jsonl   failed tool/image pairs
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LABEL_TO_MOS: Dict[str, float] = {
    "Good": 5.0,
    "Bad": 3.0,
    "Outlier": 1.0,
}
ORDINAL_LABELS = ["Outlier", "Bad", "Good"]

# Curated presets. Names are pyiqa model IDs, lower-case. These are starting
# points, not claims that one model is universally best.
TOOL_PRESETS: Dict[str, List[str]] = {
    "standard": ["brisque", "niqe", "piqe"],
    "lightweight": ["brisque", "niqe", "piqe", "cnniqa"],
    "most_used": [
        "brisque",
        "niqe",
        "musiq",
        "maniqa",
        "clipiqa",
        "topiq_nr",
        "nima",
    ],
    "best": [
        "topiq_nr",
        "maniqa",
        "musiq",
        "clipiqa",
        "liqe",
        "hyperiqa",
        "tres",
        "unique",
        "arniqa",
    ],
    "medical_adjacent": ["clipiqa", "liqe", "qualiclip"],
}

PRESET_NOTES: Dict[str, str] = {
    "standard": "Classical NR metrics: fast, CPU-friendly, widely reported.",
    "lightweight": "Classical metrics plus the small CNNIQA model.",
    "most_used": "Common recent NR baselines; moderate runtime.",
    "best": "Curated strong NR models; slower, some download large weights.",
    "medical_adjacent": (
        "General semantic NR metrics used as medical baselines. "
        "Not medical-specific and not clinically validated. "
        "Add qalign manually only if you have enough GPU/RAM."
    ),
}

# pyiqa full-reference metrics. DRIMDB has no reference images, so these are
# skipped rather than run with an invalid reference.
FR_TOOL_NAMES = {
    "ahiq",
    "ckdn",
    "clipscore",
    "cw_ssim",
    "dists",
    "dmm",
    "fid",
    "fid_dinov2",
    "fsim",
    "gmsd",
    "inception_score",
    "lpips",
    "lpips+",
    "lpips-vgg",
    "lpips-vgg+",
    "mad",
    "ms_ssim",
    "msswd",
    "nlpd",
    "pieapp",
    "psnr",
    "psnry",
    "sfid",
    "ssim",
    "ssimc",
    "stlpips",
    "stlpips-vgg",
    "topiq_fr",
    "topiq_fr-pipal",
    "vif",
    "vsi",
    "wadiqam_fr",
}


def _jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_presets() -> Dict[str, List[str]]:
    """Return a copy so callers cannot mutate the module-level presets."""
    return {name: list(tools) for name, tools in TOOL_PRESETS.items()}


def parse_tools(raw: str) -> List[str]:
    """Parse a comma-separated tool list and normalize names for pyiqa."""
    aliases = {
        "topiq": "topiq_nr",
        "topiq-nr": "topiq_nr",
        "clipiqa+": "clipiqa+",
    }
    tools: List[str] = []
    for item in raw.split(","):
        name = item.strip().lower()
        if not name:
            continue
        name = aliases.get(name, name)
        if name not in tools:
            tools.append(name)
    return tools


def resolve_tools(args: argparse.Namespace) -> List[str]:
    """Resolve --tools over --preset, with a small alias layer."""
    if args.tools:
        return parse_tools(args.tools)
    return list(TOOL_PRESETS[args.preset])


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:
        available = False

    if requested == "cuda":
        if not available:
            print("Warning: CUDA requested but unavailable; using CPU.", file=sys.stderr)
            return "cpu"
        return "cuda"
    return "cuda" if available else "cpu"


def has_drimdb_classes(path: Path) -> bool:
    return all((path / label).is_dir() for label in ("Good", "Bad", "Outlier"))


def find_drimdb_data() -> Optional[Path]:
    """Find a directory containing Good/Bad/Outlier, matching the runner logic."""
    env_dir = os.environ.get("DRIMDB_DATA_DIR")
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "data" / "raw" / "drimdb")

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates.extend(sorted(kaggle_input.glob("*")))
        candidates.extend(sorted(kaggle_input.glob("*/*")))

    for candidate in candidates:
        if has_drimdb_classes(candidate):
            return candidate
        if has_drimdb_classes(candidate / "DRIMDB"):
            return candidate
    return None


def prepare_manifest(
    manifest_path: Path,
    ground_truth_path: Path,
    data_dir: Optional[Path] = None,
) -> None:
    """Create the full DRIMDB manifest if it is not already available."""
    if manifest_path.exists():
        return
    if data_dir is None:
        data_dir = find_drimdb_data()
    if data_dir is None:
        raise FileNotFoundError(
            "DRIMDB data was not found. Attach the Kaggle dataset or set "
            "DRIMDB_DATA_DIR to a directory containing Good/Bad/Outlier."
        )

    prepare_script = REPO_ROOT / "scripts" / "data_prep" / "prepare_drimdb.py"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(prepare_script),
        "--data-dir",
        str(data_dir),
        "--all",
        "--split",
        "full",
        "--output",
        str(manifest_path),
        "--ground-truth-output",
        str(ground_truth_path),
        "--no-copy-images",
    ]
    print(f"==> Preparing DRIMDB manifest from {data_dir}")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _resolve_image_path(raw_path: str, manifest_dir: Path) -> Optional[Path]:
    candidate = Path(raw_path)
    possibilities = [
        candidate,
        Path.cwd() / candidate,
        manifest_dir / candidate,
        REPO_ROOT / candidate,
    ]
    for possibility in possibilities:
        if possibility.is_file():
            return possibility.resolve()
    return None


def load_samples(
    manifest_path: Path,
    ground_truth_path: Optional[Path],
    max_samples: int = 0,
) -> List[Dict[str, Any]]:
    """Load manifest rows and join labels from ground truth when available."""
    truth: Dict[str, Dict[str, Any]] = {}
    if ground_truth_path and ground_truth_path.exists():
        truth = {
            entry["sample_id"]: entry
            for entry in _jsonl(ground_truth_path)
            if entry.get("sample_id")
        }

    samples: List[Dict[str, Any]] = []
    missing_images: List[str] = []
    for entry in _jsonl(manifest_path):
        sample_id = entry.get("sample_id")
        if not sample_id:
            continue
        truth_entry = truth.get(sample_id, {})
        label = truth_entry.get("quality_label") or entry.get("quality_label")
        mos = truth_entry.get("mos", entry.get("mos"))
        if label not in LABEL_TO_MOS:
            continue
        if mos is None:
            mos = LABEL_TO_MOS[label]
        image = _resolve_image_path(str(entry.get("image_path", "")), manifest_path.parent)
        if image is None:
            missing_images.append(str(entry.get("image_path", "")))
            continue
        samples.append(
            {
                "sample_id": sample_id,
                "image_path": image,
                "quality_label": label,
                "mos": float(mos),
            }
        )

    if missing_images:
        print(
            f"Warning: {len(missing_images)} manifest image(s) not found; "
            f"first missing: {missing_images[0]}",
            file=sys.stderr,
        )
    if max_samples and max_samples > 0:
        samples = _stratified_limit(samples, max_samples)
    return samples


def _stratified_limit(
    samples: Sequence[Dict[str, Any]], max_samples: int
) -> List[Dict[str, Any]]:
    """Take a class-balanced prefix so smoke tests include all DRIMDB labels."""
    if max_samples >= len(samples):
        return list(samples)
    per_label = max_samples // len(ORDINAL_LABELS)
    if per_label == 0:
        return list(samples[:max_samples])

    by_label: Dict[str, List[Dict[str, Any]]] = {
        label: [sample for sample in samples if sample["quality_label"] == label]
        for label in ORDINAL_LABELS
    }
    selected: List[Dict[str, Any]] = []
    for label in ORDINAL_LABELS:
        selected.extend(by_label[label][:per_label])

    selected_ids = {sample["sample_id"] for sample in selected}
    for label in ORDINAL_LABELS:
        for sample in by_label[label][per_label:]:
            if len(selected) >= max_samples:
                break
            if sample["sample_id"] not in selected_ids:
                selected.append(sample)
                selected_ids.add(sample["sample_id"])
        if len(selected) >= max_samples:
            break
    return selected[:max_samples]


def oriented_score(raw_score: float, lower_better: bool) -> float:
    """Flip lower-is-better metrics so that larger always means better."""
    return -float(raw_score) if lower_better else float(raw_score)


def minmax_1_5(values: Sequence[float]) -> np.ndarray:
    """Map oriented scores to [1, 5] for descriptive MAE/RMSE only."""
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    if not finite.any():
        return np.full_like(array, 3.0)
    lo = float(array[finite].min())
    hi = float(array[finite].max())
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return np.full_like(array, 3.0)
    return 1.0 + 4.0 * (array - lo) / (hi - lo)


def binary_auc(
    labels: Sequence[str],
    scores: Sequence[float],
    positive: str,
    negative: str,
) -> Optional[float]:
    """Rank-based AUC with average ranks for tied scores."""
    y: List[int] = []
    values: List[float] = []
    for label, score in zip(labels, scores):
        if label == positive:
            y.append(1)
            values.append(float(score))
        elif label == negative:
            y.append(0)
            values.append(float(score))
    if not y or sum(y) == 0 or sum(y) == len(y):
        return None

    y_array = np.asarray(y, dtype=int)
    score_array = np.asarray(values, dtype=float)
    ranks = stats.rankdata(score_array, method="average")
    n_pos = int(y_array.sum())
    n_neg = len(y_array) - n_pos
    auc = (ranks[y_array == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _corr_value(result: Any) -> Optional[float]:
    value = getattr(result, "statistic", getattr(result, "correlation", result))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def compute_tool_metrics(
    tool: str,
    records: Sequence[Dict[str, Any]],
    samples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute rank/ordinal metrics for one tool from cached score records."""
    by_id = {record["sample_id"]: record for record in records}
    matched = [sample for sample in samples if sample["sample_id"] in by_id]
    if not matched:
        return {
            "tool": tool,
            "n": 0,
            "coverage": 0.0,
            "error": "no scored samples",
        }

    raw = np.asarray([by_id[s["sample_id"]]["raw_score"] for s in matched], dtype=float)
    oriented = np.asarray(
        [by_id[s["sample_id"]]["oriented_score"] for s in matched], dtype=float
    )
    mos = np.asarray([s["mos"] for s in matched], dtype=float)
    labels = [s["quality_label"] for s in matched]
    scaled = minmax_1_5(oriented)
    latencies = [
        float(by_id[s["sample_id"]].get("elapsed", 0.0)) for s in matched
    ]

    srcc = _corr_value(stats.spearmanr(oriented, mos))
    plcc = _corr_value(stats.pearsonr(oriented, mos))
    kendall = _corr_value(stats.kendalltau(oriented, mos))
    mae = float(np.mean(np.abs(scaled - mos)))
    rmse = float(np.sqrt(np.mean((scaled - mos) ** 2)))

    return {
        "tool": tool,
        "n": len(matched),
        "coverage": len(matched) / len(samples) if samples else 0.0,
        "srcc": srcc,
        "plcc": plcc,
        "kendall_tau": kendall,
        "mae": mae,
        "rmse": rmse,
        "good_bad_auc": binary_auc(labels, oriented, "Good", "Bad"),
        "good_outlier_auc": binary_auc(labels, oriented, "Good", "Outlier"),
        "bad_outlier_auc": binary_auc(labels, oriented, "Bad", "Outlier"),
        "raw_mean": float(np.mean(raw)),
        "raw_std": float(np.std(raw)),
        "raw_min": float(np.min(raw)),
        "raw_max": float(np.max(raw)),
        "scaled_mean": float(np.mean(scaled)),
        "scaled_std": float(np.std(scaled)),
        "lower_better": bool(records[0].get("lower_better", False)),
        "mean_latency_s": float(np.mean(latencies)) if latencies else None,
        "mae_scale": "minmax_1_5",
    }


def _load_cache(cache_path: Path, force: bool) -> set:
    if force and cache_path.exists():
        cache_path.unlink()
    seen = set()
    if cache_path.exists():
        for record in _jsonl(cache_path):
            if "error" in record:
                continue
            seen.add((record.get("tool"), record.get("sample_id")))
    return seen


def _make_metric(tool: str, device: str) -> Any:
    import pyiqa

    return pyiqa.create_metric(tool, device=device)


def _score_image(metric: Any, image_path: Path) -> float:
    try:
        import torch

        context = torch.no_grad()
    except ImportError:
        context = None

    if context is None:
        value = metric(str(image_path))
    else:
        with context:
            value = metric(str(image_path))

    if isinstance(value, (tuple, list)):
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value).reshape(-1)
    if array.size == 0:
        raise ValueError("metric returned an empty result")
    score = float(array[0])
    if not math.isfinite(score):
        raise ValueError(f"non-finite score: {score}")
    return score


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def print_summary(metrics: Sequence[Dict[str, Any]], sort_key: str) -> None:
    reverse = sort_key not in {"mae", "rmse", "mean_latency_s"}
    ordered = sorted(
        metrics,
        key=lambda item: (
            item.get(sort_key) is None,
            item.get(sort_key) if item.get(sort_key) is not None else 0.0,
        ),
        reverse=reverse,
    )
    header = (
        f"{'Tool':<18} {'n':>4} {'SRCC':>7} {'PLCC':>7} "
        f"{'G/B':>7} {'G/O':>7} {'B/O':>7} {'MAE':>7} {'s/img':>7}"
    )
    print()
    print(header)
    print("-" * len(header))
    for item in ordered:
        print(
            f"{item['tool']:<18} {item.get('n', 0):>4} "
            f"{_format_metric(item.get('srcc')):>7} "
            f"{_format_metric(item.get('plcc')):>7} "
            f"{_format_metric(item.get('good_bad_auc')):>7} "
            f"{_format_metric(item.get('good_outlier_auc')):>7} "
            f"{_format_metric(item.get('bad_outlier_auc')):>7} "
            f"{_format_metric(item.get('mae')):>7} "
            f"{_format_metric(item.get('mean_latency_s'), 2):>7}"
        )
    print()
    print("G/B, G/O, B/O are pairwise AUCs. MAE is on a per-tool min-max [1,5] scale.")
    print("Higher SRCC/PLCC/AUC is better; lower MAE is better.")


def write_csv(path: Path, metrics: Sequence[Dict[str, Any]]) -> None:
    columns = [
        "tool",
        "n",
        "coverage",
        "srcc",
        "plcc",
        "kendall_tau",
        "mae",
        "rmse",
        "good_bad_auc",
        "good_outlier_auc",
        "bad_outlier_auc",
        "raw_mean",
        "raw_std",
        "raw_min",
        "raw_max",
        "scaled_mean",
        "scaled_std",
        "lower_better",
        "mean_latency_s",
        "mae_scale",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for item in metrics:
            writer.writerow(
                {
                    column: "" if item.get(column) is None else item.get(column)
                    for column in columns
                }
            )


def run_benchmark(args: argparse.Namespace) -> int:
    if args.list_presets:
        for name, tools in TOOL_PRESETS.items():
            print(f"{name}: {', '.join(tools)}")
            print(f"  {PRESET_NOTES[name]}")
        return 0

    manifest_path = args.manifest
    ground_truth_path = args.ground_truth
    if not manifest_path.exists():
        if not args.prepare:
            print(f"Error: manifest not found: {manifest_path}", file=sys.stderr)
            return 1
        prepare_manifest(manifest_path, ground_truth_path, args.data_dir)

    if not ground_truth_path.exists():
        print(
            f"Warning: ground truth not found: {ground_truth_path}; "
            "using labels embedded in the manifest.",
            file=sys.stderr,
        )

    samples = load_samples(manifest_path, ground_truth_path, args.max_samples)
    if not samples:
        print("Error: no usable samples with labels and image paths.", file=sys.stderr)
        return 1

    tools = resolve_tools(args)
    if not tools:
        print("Error: no tools selected.", file=sys.stderr)
        return 1

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "tool_scores.jsonl"
    errors_path = output_dir / "tool_errors.jsonl"
    seen = _load_cache(scores_path, args.force)
    device = resolve_device(args.device)

    print(f"==> Manifest: {manifest_path}")
    print(f"==> Samples: {len(samples)}")
    print(f"==> Device: {device}")
    print(f"==> Tools: {', '.join(tools)}")
    print(f"==> Output: {output_dir}")

    tool_errors: List[Dict[str, Any]] = []
    started_all = time.time()

    for tool_index, tool in enumerate(tools, 1):
        if tool in FR_TOOL_NAMES:
            message = "full-reference tool skipped: DRIMDB has no reference images"
            print(f"==> [{tool_index}/{len(tools)}] {tool}: {message}")
            tool_errors.append({"tool": tool, "error": message})
            continue

        print(f"==> [{tool_index}/{len(tools)}] {tool}")
        try:
            metric = _make_metric(tool, device)
        except Exception as exc:
            message = f"could not create metric: {exc}"
            print(f"  ERROR: {message}", file=sys.stderr)
            tool_errors.append({"tool": tool, "error": message})
            continue

        lower_better = bool(getattr(metric, "lower_better", False))
        tool_started = time.time()
        completed = 0
        errors = 0
        for sample_index, sample in enumerate(samples, 1):
            key = (tool, sample["sample_id"])
            if key in seen:
                completed += 1
                continue
            try:
                start = time.time()
                raw_score = _score_image(metric, sample["image_path"])
                elapsed = time.time() - start
                record = {
                    "tool": tool,
                    "sample_id": sample["sample_id"],
                    "raw_score": raw_score,
                    "oriented_score": oriented_score(raw_score, lower_better),
                    "lower_better": lower_better,
                    "elapsed": elapsed,
                }
                _append_jsonl(scores_path, record)
                seen.add(key)
                completed += 1
            except Exception as exc:
                errors += 1
                tool_errors.append(
                    {
                        "tool": tool,
                        "sample_id": sample["sample_id"],
                        "image_path": str(sample["image_path"]),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                if errors <= 3:
                    print(
                        f"  warning: {sample['sample_id']} failed: {exc}",
                        file=sys.stderr,
                    )
            if completed and completed % 20 == 0:
                print(
                    f"  {completed}/{len(samples)} cached "
                    f"({time.time() - tool_started:.1f}s)",
                    flush=True,
                )

        del metric
        gc.collect()
        try:
            import torch

            if device == "cuda":
                torch.cuda.empty_cache()
        except ImportError:
            pass
        print(
            f"  done: {completed}/{len(samples)} scored, "
            f"{errors} error(s), {time.time() - tool_started:.1f}s"
        )

    records_by_tool: Dict[str, List[Dict[str, Any]]] = {tool: [] for tool in tools}
    if scores_path.exists():
        for record in _jsonl(scores_path):
            tool = record.get("tool")
            if tool in records_by_tool:
                records_by_tool[tool].append(record)

    metrics = [
        compute_tool_metrics(tool, records_by_tool[tool], samples)
        for tool in tools
        if records_by_tool[tool]
    ]

    if errors_path.exists():
        errors_path.unlink()
    for error in tool_errors:
        _append_jsonl(errors_path, error)

    summary = {
        "manifest": str(manifest_path),
        "ground_truth": str(ground_truth_path),
        "n_samples": len(samples),
        "device": device,
        "preset": args.preset if not args.tools else None,
        "tools_requested": tools,
        "sort_key": args.sort,
        "elapsed_seconds": time.time() - started_all,
        "score_scale": (
            "Rank/AUC use direction-corrected raw scores; MAE/RMSE use a "
            "per-tool min-max [1,5] mapping."
        ),
        "caveats": [
            "DRIMDB labels are categorical; pseudo-MOS spacing is arbitrary.",
            "pyiqa metrics are natural-image proxies, not medical calibration.",
            "This is not clinical validation.",
            "Tool rankings can change with sample size, device, and preprocessing.",
            "MAE/RMSE use a dataset-level min-max mapping and are descriptive only.",
        ],
        "tools": metrics,
        "errors": tool_errors,
    }
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(csv_path, metrics)

    print_summary(metrics, args.sort)
    print(f"Summary: {summary_path}")
    print(f"CSV:     {csv_path}")
    print(f"Scores:  {scores_path}")
    if tool_errors:
        print(f"Errors:  {errors_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark individual no-reference IQA tools on DRIMDB."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/drimdb_full/manifest.jsonl"),
        help="DRIMDB manifest JSONL (default: full-set manifest)",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/processed/drimdb_full/ground_truth.jsonl"),
        help="Ground-truth JSONL (default: full-set ground truth)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/drimdb_tool_benchmark"),
        help="Directory for scores, summary JSON, and summary CSV",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(TOOL_PRESETS),
        default="lightweight",
        help="Curated tool set (default: lightweight)",
    )
    parser.add_argument(
        "--tools",
        help="Comma-separated pyiqa tool names; overrides --preset",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Limit samples for a smoke test (0 = all)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="DRIMDB parent containing Good/Bad/Outlier; used only when preparing",
    )
    parser.add_argument(
        "--prepare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prepare the full manifest automatically when it is missing",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device (default: auto)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore and replace the existing score cache",
    )
    parser.add_argument(
        "--sort",
        default="good_bad_auc",
        help="Summary sort key (default: good_bad_auc)",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print curated tool presets and exit",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
