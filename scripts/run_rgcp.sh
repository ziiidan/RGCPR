#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ACTION="${1:-preflight}"
DATASET="${DATASET:-cifar10}"
BUDGET="${BUDGET:-tight}"
SEEDS="${SEEDS:-1}"
DATA_ROOT="${DATA_ROOT:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/rgcpr}"
RUN_POLICY="${RUN_POLICY:-fail}"
DOWNLOAD_DATA="${DOWNLOAD_DATA:-0}"
ALLOW_WEIGHT_DOWNLOAD="${ALLOW_WEIGHT_DOWNLOAD:-0}"
DIRICHLET_ALPHA="${DIRICHLET_ALPHA:-0.3}"
DIRICHLET_MIN_EXAMPLES_PER_CLASS="${DIRICHLET_MIN_EXAMPLES_PER_CLASS:-20}"
GPU_ID="${GPU_ID:-0}"

readonly MODE="receiver_guided_vnext_cached_lru_guard_prune"
readonly GUARD_CURRENT_GAIN_FLOOR="-0.005"
readonly GUARD_OLD_TASK_RISK_BUDGET="0.03"
readonly GUARD_GAIN_RISK_CREDIT="2.0"

case "$DATASET" in
  cifar10|cifar100) ;;
  *) echo "DATASET must be cifar10 or cifar100" >&2; exit 2 ;;
esac
case "$ACTION" in
  preflight|smoke|formal) ;;
  *) echo "Usage: $0 {preflight|smoke|formal}" >&2; exit 2 ;;
esac
case "$BUDGET" in
  tight|loose) ;;
  *) echo "BUDGET must be tight or loose" >&2; exit 2 ;;
esac

if [[ "$ACTION" == "smoke" || "$ACTION" == "preflight" ]]; then
  CONFIG="configs/rgcpr_${DATASET}_smoke.yaml"
else
  CONFIG="configs/rgcpr_${DATASET}_${BUDGET}.yaml"
fi

mkdir -p "$OUTPUT_DIR/logs"
for seed in $SEEDS; do
  experiment="rgcpr_${DATASET}_${ACTION}_${BUDGET}"
  log_file="$OUTPUT_DIR/logs/${experiment}_seed_${seed}.terminal.log"
  policy="$RUN_POLICY"
  [[ "$ACTION" == "preflight" ]] && policy="overwrite"
  args=(
    python3 run_rgcp.py
    --config "$CONFIG"
    --experiment-name "$experiment"
    --mode "$MODE"
    --seed "$seed"
    --output-dir "$OUTPUT_DIR"
    --data-root "$DATA_ROOT"
    --device cuda:0
    --existing-run-policy "$policy"
    --partition-strategy dirichlet
    --dirichlet-alpha "$DIRICHLET_ALPHA"
    --dirichlet-min-examples-per-class "$DIRICHLET_MIN_EXAMPLES_PER_CLASS"
    --data-access-policy matched_reserved_split
    --vnext-guard-current-gain-floor "$GUARD_CURRENT_GAIN_FLOOR"
    --vnext-guard-old-task-risk-budget "$GUARD_OLD_TASK_RISK_BUDGET"
    --vnext-guard-gain-risk-credit "$GUARD_GAIN_RISK_CREDIT"
  )
  [[ "$DOWNLOAD_DATA" == "1" ]] && args+=(--download-data) || args+=(--no-download-data)
  [[ "$ALLOW_WEIGHT_DOWNLOAD" == "1" ]] && args+=(--allow-weight-download) || args+=(--no-weight-download)
  if [[ "$ACTION" == "preflight" ]]; then
    args+=(--preflight-only)
  fi

  echo "[$ACTION] dataset=$DATASET budget=$BUDGET seed=$seed gpu=$GPU_ID"
  PYTHONHASHSEED="$seed" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    CUDA_VISIBLE_DEVICES="$GPU_ID" "${args[@]}" > "$log_file" 2>&1
  cat "$log_file"
done
