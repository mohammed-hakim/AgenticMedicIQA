#!/usr/bin/env bash
# Run the full 216-image DRIMDB evaluation on Linux or Kaggle.
#
# The script finds DRIMDB in this order:
#   1. $DRIMDB_DATA_DIR, if set
#   2. data/raw/drimdb (or its nested DRIMDB directory)
#   3. /kaggle/input/* (a dataset attached with "Add Input")
#   4. a fresh download, with the Kaggle CLI as fallback
#
# Prerequisites:
#   - Repository dependencies installed
#   - OPENAI_API_KEY set when using an OpenAI backend
#
# Usage:
#   bash scripts/run_drimdb_full.sh
#
# Optional environment variables:
#   AGENTIC_BACKEND          VLM backend (default: openai.gpt-6-luna)
#   DRIMDB_DATA_DIR          Parent of Good/Bad/Outlier (or of DRIMDB)
#   DRIMDB_OUTPUT            Prediction JSONL (default: results/drimdb_full.jsonl)
#   DRIMDB_CHUNK_SIZE        Samples per inference chunk (default: 50)
#   DRIMDB_MAX_CHUNKS        Maximum chunks per invocation (default: 12)
#   DRIMDB_SMOKE_TEST        Set to 0 to skip the one-sample smoke test
#   DRIMDB_ALLOW_PARTIAL     Set to 1 to continue when counts differ from 216
#   DRIMDB_PROGRESS_INTERVAL Seconds between progress lines (default: 30)
#   AGENTIC_EXCLUDED_TOOLS   Tools to hide (default: QAlign)
#   PYTHON                   Python executable (default: python)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export AGENTIC_ROOT="$REPO_ROOT"
export PYTHONUNBUFFERED=1
export AGENTIC_EXCLUDED_TOOLS="${AGENTIC_EXCLUDED_TOOLS:-QAlign}"

PYTHON="${PYTHON:-python}"
BACKEND="${AGENTIC_BACKEND:-openai.gpt-6-luna}"
OUTPUT="${DRIMDB_OUTPUT:-results/drimdb_full.jsonl}"
CHUNK_SIZE="${DRIMDB_CHUNK_SIZE:-50}"
MAX_CHUNKS="${DRIMDB_MAX_CHUNKS:-12}"
PROCESSED_DIR="data/processed/drimdb_full"
MANIFEST="$PROCESSED_DIR/manifest.jsonl"
GROUND_TRUTH="$PROCESSED_DIR/ground_truth.jsonl"
EVAL_ALL="results/drimdb_full_eval.json"
EVAL_GOOD_BAD="results/drimdb_full_eval_good_bad.json"
EVAL_TOOL_MEAN="results/drimdb_full_eval_tool_mean.json"
CALIBRATION="results/drimdb_full_calibration.json"
SMOKE_OUTPUT="results/drimdb_full_smoke.jsonl"
REQUEST_COUNT_FILE="results/drimdb_full_requests.txt"
DATASET_URL="https://www.kaggle.com/api/v1/datasets/download/subhajournal/drimdb-diabetic-retinopathy-images-database"

if [[ "$BACKEND" == openai.* ]] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Error: OPENAI_API_KEY is not set; the pipeline would write error records." >&2
  exit 1
fi

echo "==> Repository: $REPO_ROOT"
echo "==> Backend: $BACKEND"
echo "==> Excluded tools: $AGENTIC_EXCLUDED_TOOLS"

has_drimdb_classes() {
  [ -d "$1/Good" ] && [ -d "$1/Bad" ] && [ -d "$1/Outlier" ]
}

find_drimdb_data() {
  local candidate
  for candidate in data/raw/drimdb /kaggle/input/* /kaggle/input/*/*; do
    if has_drimdb_classes "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
    if has_drimdb_classes "$candidate/DRIMDB"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

DATA_DIR=""
if [ -n "${DRIMDB_DATA_DIR:-}" ]; then
  if has_drimdb_classes "$DRIMDB_DATA_DIR" || has_drimdb_classes "$DRIMDB_DATA_DIR/DRIMDB"; then
    DATA_DIR="$DRIMDB_DATA_DIR"
  else
    echo "Error: DRIMDB_DATA_DIR=$DRIMDB_DATA_DIR does not contain Good/Bad/Outlier." >&2
    exit 1
  fi
else
  DATA_DIR="$(find_drimdb_data || true)"
fi

if [ -z "$DATA_DIR" ]; then
  echo "==> DRIMDB not found; attempting download"
  DATA_PARENT="data/raw/drimdb"
  mkdir -p "$DATA_PARENT"

  if [ ! -f "$DATA_PARENT/drimdb.zip" ]; then
    if ! curl -L --fail --retry 3 -o "$DATA_PARENT/drimdb.zip" "$DATASET_URL"; then
      rm -f "$DATA_PARENT/drimdb.zip"
      echo "==> Direct download failed"
    fi
  fi

  if [ -f "$DATA_PARENT/drimdb.zip" ]; then
    unzip -q -o "$DATA_PARENT/drimdb.zip" -d "$DATA_PARENT"
  elif command -v kaggle >/dev/null 2>&1; then
    echo "==> Trying the Kaggle CLI"
    kaggle datasets download \
      -d subhajournal/drimdb-diabetic-retinopathy-images-database \
      -p "$DATA_PARENT" --unzip || true
  fi

  DATA_DIR="$(find_drimdb_data || true)"
fi

if [ -z "$DATA_DIR" ]; then
  cat >&2 <<'EOF'
Error: DRIMDB data is not available.

In Kaggle, attach the dataset as notebook input:
  Add Input -> Datasets -> search
  "drimdb-diabetic-retinopathy-images-database" -> Add

This script auto-detects /kaggle/input/<dataset>/DRIMDB, so you do not need
to copy it. Then rerun this script.
EOF
  exit 1
fi

echo "==> Using DRIMDB data from $DATA_DIR"

echo "==> Preparing the full manifest"
"$PYTHON" scripts/data_prep/prepare_drimdb.py \
  --data-dir "$DATA_DIR" \
  --all \
  --split full \
  --output "$MANIFEST" \
  --ground-truth-output "$GROUND_TRUTH" \
  --no-copy-images

"$PYTHON" - "$GROUND_TRUTH" "${DRIMDB_ALLOW_PARTIAL:-0}" <<'PY'
import collections
import json
import sys

path = sys.argv[1]
allow_partial = sys.argv[2] == "1"
counts = collections.Counter()
with open(path, encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if line:
            counts[json.loads(line)["quality_label"]] += 1

total = sum(counts.values())
print(
    "==> Manifest counts: "
    f"total={total} Good={counts.get('Good', 0)} "
    f"Bad={counts.get('Bad', 0)} Outlier={counts.get('Outlier', 0)}"
)

expected = {"Good": 125, "Bad": 69, "Outlier": 22}
if not allow_partial and (total != 216 or dict(counts) != expected):
    print(
        "Error: expected total=216 with Good=125, Bad=69, Outlier=22.",
        file=sys.stderr,
    )
    print(
        "Set DRIMDB_ALLOW_PARTIAL=1 to continue with a different image set.",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY

TOTAL="$("$PYTHON" -c "import sys; print(sum(1 for line in open(sys.argv[1], encoding='utf-8') if line.strip()))" "$GROUND_TRUTH")"
mkdir -p results

# A fresh run starts request accounting at zero. A resumed run keeps the
# counter so the displayed request total continues across chunk boundaries.
if [ ! -s "$OUTPUT" ]; then
  rm -f "$REQUEST_COUNT_FILE"
fi

if [ "${DRIMDB_DRY_RUN:-0}" = "1" ]; then
  echo "==> DRIMDB_DRY_RUN=1; stopping before inference"
  exit 0
fi

count_scored() {
  "$PYTHON" - "$1" <<'PY'
import json
import sys

seen = set()
try:
    handle = open(sys.argv[1], encoding="utf-8")
except FileNotFoundError:
    print(0)
    raise SystemExit

with handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        sample_id = record.get("sample_id")
        if not sample_id:
            continue
        score = record.get("quality_score")
        if score is None:
            summarizer = record.get("summarizer_result")
            if isinstance(summarizer, dict):
                score = summarizer.get("quality_score")
        if score is not None:
            seen.add(str(sample_id))
print(len(seen))
PY
}

if [ ! -s "$OUTPUT" ] && [ "${DRIMDB_SMOKE_TEST:-1}" = "1" ]; then
  echo "==> Smoke test on one sample"
  rm -f "$SMOKE_OUTPUT"
  "$PYTHON" run_pipeline.py \
    --input "$MANIFEST" \
    --output "$SMOKE_OUTPUT" \
    --max-samples 1 \
    --max-replan 1 \
    --backend-override "planner.backend=$BACKEND" \
    --backend-override "executor.backend=$BACKEND" \
    --backend-override "summarizer.backend=$BACKEND"

  if [ "$(count_scored "$SMOKE_OUTPUT")" -lt 1 ]; then
    echo "Error: smoke test did not produce a quality score." >&2
    "$PYTHON" - "$SMOKE_OUTPUT" <<'PY' >&2
import json
import sys

for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    record = json.loads(line)
    details = (record.get("metadata") or {}).get("error_details")
    print(json.dumps(details or record, indent=2))
PY
    exit 1
  fi
  echo "==> Smoke test passed"
else
  echo "==> Skipping smoke test"
fi

show_progress() {
  while true; do
    local images requests
    images="$(count_scored "$OUTPUT")"
    requests="$(cat "$REQUEST_COUNT_FILE" 2>/dev/null || echo 0)"
    printf 'image %s/%s | requests %s\n' "$images" "$TOTAL" "$requests"
    sleep "${DRIMDB_PROGRESS_INTERVAL:-30}"
  done
}

show_progress &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT

previous_scored=-1
stalled_chunks=0

for ((chunk = 1; chunk <= MAX_CHUNKS; chunk++)); do
  scored="$(count_scored "$OUTPUT")"
  echo "==> Chunk $chunk: $scored/$TOTAL samples already scored"
  if [ "$scored" -ge "$TOTAL" ]; then
    break
  fi

  AGENTIC_PROGRESS_ONLY=1 \
  AGENTIC_REQUEST_COUNT_FILE="$REQUEST_COUNT_FILE" \
  "$PYTHON" run_pipeline.py \
    --input "$MANIFEST" \
    --output "$OUTPUT" \
    --resume \
    --retry-missing-score \
    --max-samples "$CHUNK_SIZE" \
    --max-replan 1 \
    --backend-override "planner.backend=$BACKEND" \
    --backend-override "executor.backend=$BACKEND" \
    --backend-override "summarizer.backend=$BACKEND"

  scored="$(count_scored "$OUTPUT")"
  if [ "$scored" -le "$previous_scored" ]; then
    stalled_chunks=$((stalled_chunks + 1))
  else
    stalled_chunks=0
  fi
  previous_scored="$scored"

  if [ "$stalled_chunks" -ge 2 ]; then
    echo "Warning: two chunks made no progress; stopping to avoid repeated failures." >&2
    echo "Inspect $OUTPUT and the pipeline logs, then rerun this script." >&2
    break
  fi
done

kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
trap - EXIT

FINAL_SCORED="$(count_scored "$OUTPUT")"
echo "==> Scored samples: $FINAL_SCORED/$TOTAL"
if [ "$FINAL_SCORED" -lt "$TOTAL" ]; then
  echo "Warning: the evaluation below covers only $FINAL_SCORED samples." >&2
  echo "Rerun this script to resume before reporting full-set numbers." >&2
fi

echo "==> Evaluating all three classes"
"$PYTHON" scripts/eval_medical_iqa.py \
  --input "$OUTPUT" \
  --ground-truth "$GROUND_TRUTH" \
  --output "$EVAL_ALL"

echo "==> Evaluating the Good-vs-Bad sensitivity analysis"
"$PYTHON" scripts/eval_medical_iqa.py \
  --input "$OUTPUT" \
  --ground-truth "$GROUND_TRUTH" \
  --exclude-labels Outlier \
  --output "$EVAL_GOOD_BAD"

echo "==> Evaluating the classical-QC tool baseline"
"$PYTHON" scripts/eval_medical_iqa.py \
  --input "$OUTPUT" \
  --ground-truth "$GROUND_TRUTH" \
  --score-source tool_mean \
  --output "$EVAL_TOOL_MEAN"

echo "==> Running 5-fold out-of-fold calibration diagnostics"
"$PYTHON" scripts/calibrate_scores.py \
  --input "$EVAL_ALL" \
  --output "$CALIBRATION"

echo "==> Done"
echo "    predictions:       $OUTPUT"
echo "    all classes:       $EVAL_ALL"
echo "    Good-vs-Bad:       $EVAL_GOOD_BAD"
echo "    tool baseline:     $EVAL_TOOL_MEAN"
echo "    calibration:       $CALIBRATION"
