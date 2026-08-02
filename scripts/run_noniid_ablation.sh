#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ACTION="${1:-plan}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/noniid_ablation}"
DATA_ROOT="${DATA_ROOT:-data}"
DATASETS="${DATASETS:-cifar10 cifar100}"
ALPHAS="${ALPHAS:-0.3 0.5}"
CAMPAIGNS="${CAMPAIGNS:-tight loose}"
SEEDS="${SEEDS:-1 2 42}"
SMOKE_SEEDS="${SMOKE_SEEDS:-1}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
GPU_IDS="${GPU_IDS:-0 1}"
RUN_POLICY="${RUN_POLICY:-fail}"
DOWNLOAD_DATA="${DOWNLOAD_DATA:-0}"
ALLOW_WEIGHT_DOWNLOAD="${ALLOW_WEIGHT_DOWNLOAD:-0}"

VARIANTS="${VARIANTS:-local_only direct_no_cache cache_no_guard current_gain_only hard_guard rgcpr}"

# Fixed method configuration. Only the current-gain-only ablation disables the
# historical-risk constraint while retaining the same proposal and decision path.
readonly GUARD_CURRENT_GAIN_FLOOR="-0.005"
readonly GUARD_OLD_TASK_RISK_BUDGET="0.03"
readonly GUARD_GAIN_RISK_CREDIT="2.0"
readonly CURRENT_GAIN_ONLY_RISK_BUDGET="1e30"

read -r -a GPU_LIST <<< "$GPU_IDS"

if (( MAX_PARALLEL < 1 || MAX_PARALLEL > ${#GPU_LIST[@]} )); then
  echo "MAX_PARALLEL must be between 1 and the number of GPU_IDS" >&2
  exit 2
fi

word_count() {
  wc -w <<< "$1" | tr -d ' '
}

validate_inputs() {
  local dataset campaign variant
  for dataset in $DATASETS; do
    if [[ "$dataset" != "cifar10" && "$dataset" != "cifar100" ]]; then
      echo "Unsupported dataset: $dataset" >&2
      exit 2
    fi
  done
  for campaign in $CAMPAIGNS; do
    if [[ "$campaign" != "tight" && "$campaign" != "loose" ]]; then
      echo "Unsupported campaign: $campaign" >&2
      exit 2
    fi
  done
  for variant in $VARIANTS; do
    case "$variant" in
      local_only|direct_no_cache|cache_no_guard|current_gain_only|hard_guard|rgcpr) ;;
      *) echo "Unsupported variant: $variant" >&2; exit 2 ;;
    esac
  done
}

config_for() {
  local dataset="$1" campaign="$2"
  case "$campaign" in
    gpu_smoke) campaign="smoke" ;;
    full_tight) campaign="tight" ;;
    full_loose) campaign="loose" ;;
  esac
  echo "configs/rgcpr_${dataset}_${campaign}.yaml"
}

mode_for() {
  case "$1" in
    local_only) echo "local_only" ;;
    direct_no_cache) echo "fedavg_prompt" ;;
    cache_no_guard) echo "cached_prompt_lru" ;;
    current_gain_only) echo "receiver_guided_vnext_cached_lru_hard_guard" ;;
    hard_guard) echo "receiver_guided_vnext_cached_lru_hard_guard" ;;
    rgcpr) echo "receiver_guided_vnext_cached_lru_guard_prune" ;;
  esac
}

expected_count() {
  local seed_count campaign_count alpha_count
  if [[ "$ACTION" == "smoke" ]]; then
    seed_count="$(word_count "$SMOKE_SEEDS")"
    echo $(( $(word_count "$DATASETS") * $(word_count "$VARIANTS") * seed_count ))
    return
  fi
  seed_count="$(word_count "$SEEDS")"
  campaign_count="$(word_count "$CAMPAIGNS")"
  alpha_count="$(word_count "$ALPHAS")"
  echo $(( $(word_count "$DATASETS") * alpha_count * campaign_count * $(word_count "$VARIANTS") * seed_count ))
}

validate_inputs

if [[ "$ACTION" == "plan" ]]; then
  echo "Datasets: $DATASETS"
  echo "Dirichlet alphas: $ALPHAS"
  echo "Campaigns: $CAMPAIGNS"
  echo "Variants: $VARIANTS"
  echo "Formal seeds: $SEEDS"
  echo "Expected formal runs: $(expected_count)"
  exit 0
fi

case "$ACTION" in
  preflight|smoke|formal) ;;
  *) echo "Usage: $0 {plan|preflight|smoke|formal}" >&2; exit 2 ;;
esac

ACTION_OUTPUT_DIR="$OUTPUT_DIR/$ACTION"
mkdir -p "$ACTION_OUTPUT_DIR/logs"
pending_pids=""
pending_labels=""
pending_count=0
job_index=0

wait_batch() {
  local pid label_index label failed
  failed=0
  label_index=1
  for pid in $pending_pids; do
    label="$(echo "$pending_labels" | cut -d'|' -f"$label_index")"
    if ! wait "$pid"; then
      echo "FAILED: $label" >&2
      failed=1
    fi
    label_index=$((label_index + 1))
  done
  pending_pids=""
  pending_labels=""
  pending_count=0
  (( failed == 0 ))
}

launch_run() {
  local dataset="$1" alpha="$2" campaign="$3" variant="$4" seed="$5"
  local config mode alpha_tag experiment_name gpu log_file label policy risk credit
  local -a python_args

  config="$(config_for "$dataset" "$campaign")"
  if [[ ! -f "$config" ]]; then
    echo "Missing config: $config" >&2
    exit 1
  fi
  mode="$(mode_for "$variant")"
  alpha_tag="${alpha/./}"
  experiment_name="rgcpr_ablation_${dataset}_a${alpha_tag}_${campaign}_${variant}"
  gpu="${GPU_LIST[$((job_index % ${#GPU_LIST[@]}))]}"
  job_index=$((job_index + 1))
  label="$experiment_name/$mode/seed_$seed"
  log_file="$ACTION_OUTPUT_DIR/logs/${experiment_name}_seed_${seed}.terminal.log"
  policy="$RUN_POLICY"
  risk="$GUARD_OLD_TASK_RISK_BUDGET"
  credit="$GUARD_GAIN_RISK_CREDIT"

  if [[ "$variant" == "current_gain_only" ]]; then
    risk="$CURRENT_GAIN_ONLY_RISK_BUDGET"
    credit="0.0"
  fi
  if [[ "$ACTION" == "preflight" ]]; then
    policy="overwrite"
  fi

  python_args=(
    python3 run_rgcp.py
    --config "$config"
    --mode "$mode"
    --seed "$seed"
    --experiment-name "$experiment_name"
    --output-dir "$ACTION_OUTPUT_DIR"
    --data-root "$DATA_ROOT"
    --device cuda:0
    --existing-run-policy "$policy"
    --partition-strategy dirichlet
    --dirichlet-alpha "$alpha"
    --dirichlet-min-examples-per-class 20
    --data-access-policy matched_reserved_split
    --vnext-guard-current-gain-floor "$GUARD_CURRENT_GAIN_FLOOR"
    --vnext-guard-old-task-risk-budget "$risk"
    --vnext-guard-gain-risk-credit "$credit"
  )
  [[ "$DOWNLOAD_DATA" == "1" ]] && python_args+=(--download-data) || python_args+=(--no-download-data)
  [[ "$ALLOW_WEIGHT_DOWNLOAD" == "1" ]] && python_args+=(--allow-weight-download) || python_args+=(--no-weight-download)
  [[ "$ACTION" == "preflight" ]] && python_args+=(--preflight-only)

  echo "[$ACTION] dataset=$dataset alpha=$alpha campaign=$campaign variant=$variant seed=$seed physical_gpu=$gpu log=$log_file"
  PYTHONHASHSEED="$seed" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    CUDA_VISIBLE_DEVICES="$gpu" "${python_args[@]}" > "$log_file" 2>&1 &
  pending_pids="$pending_pids $!"
  pending_labels="${pending_labels:+$pending_labels|}$label"
  pending_count=$((pending_count + 1))
  if (( pending_count >= MAX_PARALLEL )); then
    wait_batch
  fi
}

if [[ "$ACTION" == "smoke" ]]; then
  for dataset in $DATASETS; do
    for variant in $VARIANTS; do
      for seed in $SMOKE_SEEDS; do
        launch_run "$dataset" "0.3" "gpu_smoke" "$variant" "$seed"
      done
    done
  done
else
  run_seeds="$SEEDS"
  if [[ "$ACTION" == "preflight" ]]; then
    run_seeds="1"
  fi
  for dataset in $DATASETS; do
    for alpha in $ALPHAS; do
      for campaign in $CAMPAIGNS; do
        for variant in $VARIANTS; do
          for seed in $run_seeds; do
            launch_run "$dataset" "$alpha" "full_$campaign" "$variant" "$seed"
          done
        done
      done
    done
  done
fi

if (( pending_count > 0 )); then
  wait_batch
fi

if [[ "$ACTION" != "preflight" ]]; then
  expected="$(expected_count)"
  actual="$(find "$ACTION_OUTPUT_DIR" -type f -name summary.json | wc -l | tr -d ' ')"
  echo "Summary count: $actual/$expected"
  if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: incomplete campaign: expected $expected summary.json files, found $actual" >&2
    exit 1
  fi
fi

echo "Completed: $ACTION_OUTPUT_DIR"
