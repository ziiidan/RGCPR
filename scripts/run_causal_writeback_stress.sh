#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ACTION="${1:-plan}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_writeback_stress/${ACTION}}"
DATA_ROOT="${DATA_ROOT:-data}"
DATASETS="${DATASETS:-cifar10 cifar100}"
BUDGETS="${BUDGETS:-tight loose}"
SCENARIOS="${SCENARIOS:-stale_burst unreliable_peer complementary_mismatch}"
LEVELS="${LEVELS:-moderate severe}"
SEEDS="${SEEDS:-1 2 42}"
GPU_IDS="${GPU_IDS:-0 1}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
RUN_POLICY="${RUN_POLICY:-fail}"
DOWNLOAD_DATA="${DOWNLOAD_DATA:-0}"
ALLOW_WEIGHT_DOWNLOAD="${ALLOW_WEIGHT_DOWNLOAD:-0}"
DIRICHLET_ALPHA="${DIRICHLET_ALPHA:-0.3}"
DIRICHLET_MIN_EXAMPLES_PER_CLASS="${DIRICHLET_MIN_EXAMPLES_PER_CLASS:-20}"

readonly MODE="receiver_guided_vnext_cached_lru_guard_prune"
readonly GUARD_CURRENT_GAIN_FLOOR="-0.005"
readonly GUARD_OLD_TASK_RISK_BUDGET="0.03"
readonly GUARD_GAIN_RISK_CREDIT="2.0"

read -r -a GPU_LIST <<< "$GPU_IDS"

word_count() {
  wc -w <<< "$1" | tr -d ' '
}

validate_inputs() {
  local dataset budget scenario level
  (( MAX_PARALLEL >= 1 )) || { echo "MAX_PARALLEL must be positive" >&2; exit 2; }
  (( ${#GPU_LIST[@]} >= 1 )) || {
    echo "GPU_IDS must contain at least one GPU id" >&2
    exit 2
  }
  (( MAX_PARALLEL <= ${#GPU_LIST[@]} )) || {
    echo "MAX_PARALLEL cannot exceed available GPU_IDS" >&2
    exit 2
  }
  for dataset in $DATASETS; do
    [[ "$dataset" == "cifar10" || "$dataset" == "cifar100" ]] || {
      echo "Unsupported dataset: $dataset" >&2; exit 2;
    }
  done
  for budget in $BUDGETS; do
    [[ "$budget" == "tight" || "$budget" == "loose" ]] || {
      echo "Unsupported budget: $budget" >&2; exit 2;
    }
  done
  for scenario in $SCENARIOS; do
    case "$scenario" in
      stale_burst|unreliable_peer|complementary_mismatch) ;;
      *) echo "Unsupported scenario: $scenario" >&2; exit 2 ;;
    esac
  done
  for level in $LEVELS; do
    [[ "$level" == "moderate" || "$level" == "severe" ]] || {
      echo "Unsupported level: $level" >&2; exit 2;
    }
  done
}

config_for() {
  local dataset="$1" budget="$2"
  local config="configs/rgcpr_${dataset}_${budget}.yaml"
  [[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 2; }
  printf '%s\n' "$config"
}

agent_groups_for() {
  local dataset="$1"
  if [[ "$dataset" == "cifar10" || "$dataset" == "cifar100" ]]; then
    printf '%s\n' "0,1|3,4"
  fi
}

scenario_args() {
  local scenario="$1" level="$2"
  SCENARIO_ARGS=(--stress-scenario "$scenario" --stress-level "$level")
  case "$scenario:$level" in
    stale_burst:moderate)
      SCENARIO_ARGS+=(
        --partition-strategy dirichlet
        --dirichlet-alpha "$DIRICHLET_ALPHA"
        --dirichlet-min-examples-per-class "$DIRICHLET_MIN_EXAMPLES_PER_CLASS"
        --stress-isolation-start-round 1
        --stress-isolation-end-round 3
        --stress-shock-round 4
        --stress-min-packet-age-rounds 3
        --stress-candidate-count 4
        --stress-observation-horizon 4
      )
      ;;
    stale_burst:severe)
      SCENARIO_ARGS+=(
        --partition-strategy dirichlet
        --dirichlet-alpha "$DIRICHLET_ALPHA"
        --dirichlet-min-examples-per-class "$DIRICHLET_MIN_EXAMPLES_PER_CLASS"
        --stress-isolation-start-round 1
        --stress-isolation-end-round 5
        --stress-shock-round 6
        --stress-min-packet-age-rounds 5
        --stress-candidate-count 8
        --stress-observation-horizon 3
      )
      ;;
    unreliable_peer:moderate)
      SCENARIO_ARGS+=(
        --partition-strategy dirichlet
        --dirichlet-alpha "$DIRICHLET_ALPHA"
        --dirichlet-min-examples-per-class "$DIRICHLET_MIN_EXAMPLES_PER_CLASS"
        --stress-shock-round 4
        --stress-candidate-count 4
        --stress-observation-horizon 4
        --unreliable-corruption-kind symmetric_label_noise
        --unreliable-label-noise-rate 0.20
        --unreliable-start-round 0
        --unreliable-end-round 3
      )
      ;;
    unreliable_peer:severe)
      SCENARIO_ARGS+=(
        --partition-strategy dirichlet
        --dirichlet-alpha "$DIRICHLET_ALPHA"
        --dirichlet-min-examples-per-class "$DIRICHLET_MIN_EXAMPLES_PER_CLASS"
        --stress-shock-round 6
        --stress-candidate-count 8
        --stress-observation-horizon 3
        --unreliable-corruption-kind symmetric_label_noise
        --unreliable-label-noise-rate 0.40
        --unreliable-start-round 0
        --unreliable-end-round 5
      )
      ;;
    complementary_mismatch:moderate)
      SCENARIO_ARGS+=(
        --partition-strategy complementary_pair
        --complementary-dominant-fraction 0.85
        --stress-shock-round 4
        --stress-candidate-count 4
        --stress-observation-horizon 4
      )
      ;;
    complementary_mismatch:severe)
      SCENARIO_ARGS+=(
        --partition-strategy complementary_pair
        --complementary-dominant-fraction 0.95
        --stress-shock-round 6
        --stress-candidate-count 8
        --stress-observation-horizon 3
      )
      ;;
  esac
}

common_args() {
  local config="$1" experiment="$2" seed="$3" sources="$4" receivers="$5"
  COMMON_ARGS=(
    python3 run_rgcp.py
    --config "$config"
    --mode "$MODE"
    --seed "$seed"
    --experiment-name "$experiment"
    --output-dir "$OUTPUT_DIR"
    --data-root "$DATA_ROOT"
    --device cuda:0
    --existing-run-policy "$RUN_POLICY"
    --data-access-policy matched_reserved_split
    --stress-source-agents "$sources"
    --stress-receiver-agents "$receivers"
    --vnext-guard-current-gain-floor "$GUARD_CURRENT_GAIN_FLOOR"
    --vnext-guard-old-task-risk-budget "$GUARD_OLD_TASK_RISK_BUDGET"
    --vnext-guard-gain-risk-credit "$GUARD_GAIN_RISK_CREDIT"
    --causal-writeback-enabled
  )
  [[ "$DOWNLOAD_DATA" == "1" ]] \
    && COMMON_ARGS+=(--download-data) \
    || COMMON_ARGS+=(--no-download-data)
  [[ "$ALLOW_WEIGHT_DOWNLOAD" == "1" ]] \
    && COMMON_ARGS+=(--allow-weight-download) \
    || COMMON_ARGS+=(--no-weight-download)
}

run_pair() {
  local dataset="$1" budget="$2" scenario="$3" level="$4" seed="$5" gpu="$6"
  local config groups sources receivers pair_id guard_experiment no_guard_experiment
  local guard_log no_guard_log guard_dir event_fields target_round target_agent state_hash
  config="$(config_for "$dataset" "$budget")"
  groups="$(agent_groups_for "$dataset")"
  sources="${groups%%|*}"
  receivers="${groups##*|}"
  pair_id="rgcp_causal_${dataset}_${budget}_${scenario}_${level}_seed_${seed}"
  guard_experiment="${pair_id}_guard"
  no_guard_experiment="${pair_id}_no_guard"
  guard_log="$OUTPUT_DIR/logs/${guard_experiment}.terminal.log"
  no_guard_log="$OUTPUT_DIR/logs/${no_guard_experiment}.terminal.log"

  scenario_args "$scenario" "$level"
  common_args "$config" "$guard_experiment" "$seed" "$sources" "$receivers"
  if [[ "$ACTION" == "smoke" ]]; then
    COMMON_ARGS+=(
      --max-train-batches 1
      --max-eval-batches 1
      --causal-allow-unchanged-proposal
    )
  fi
  COMMON_ARGS+=(--causal-writeback-branch guard "${SCENARIO_ARGS[@]}")
  echo "[guard] pair=$pair_id gpu=$gpu log=$guard_log"
  PYTHONHASHSEED="$seed" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    CUDA_VISIBLE_DEVICES="$gpu" "${COMMON_ARGS[@]}" > "$guard_log" 2>&1

  guard_dir="$OUTPUT_DIR/$guard_experiment/$MODE/seed_$seed"
  event_fields="$(python3 - "$guard_dir/causal_writeback_event.csv" <<'PY'
import csv
import sys
with open(sys.argv[1], encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
if len(rows) != 1:
    raise SystemExit(f"Expected one guard causal event, found {len(rows)}")
row = rows[0]
print(row["round"], row["agent_id"], row["pre_state_sha256"])
PY
)"
  read -r target_round target_agent state_hash <<< "$event_fields"

  common_args "$config" "$no_guard_experiment" "$seed" "$sources" "$receivers"
  if [[ "$ACTION" == "smoke" ]]; then
    COMMON_ARGS+=(
      --max-train-batches 1
      --max-eval-batches 1
      --causal-allow-unchanged-proposal
    )
  fi
  COMMON_ARGS+=(
    --causal-writeback-branch no_guard
    --causal-target-round "$target_round"
    --causal-target-agent "$target_agent"
    --causal-expected-pre-state-sha256 "$state_hash"
    "${SCENARIO_ARGS[@]}"
  )
  echo "[no_guard] pair=$pair_id gpu=$gpu target=${target_round}/${target_agent} log=$no_guard_log"
  PYTHONHASHSEED="$seed" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    CUDA_VISIBLE_DEVICES="$gpu" "${COMMON_ARGS[@]}" > "$no_guard_log" 2>&1
}

validate_inputs

case "$ACTION" in
  plan)
    conditions=$((
      $(word_count "$DATASETS")
      * $(word_count "$BUDGETS")
      * $(word_count "$SCENARIOS")
      * $(word_count "$LEVELS")
      * $(word_count "$SEEDS")
    ))
    echo "Paired conditions: $conditions"
    echo "Total trajectories: $((conditions * 2))"
    echo "Datasets: $DATASETS"
    echo "Budgets: $BUDGETS"
    echo "Scenarios: $SCENARIOS"
    echo "Levels: $LEVELS"
    echo "Seeds: $SEEDS"
    exit 0
    ;;
  preflight)
    RUN_POLICY="overwrite"
    config="$(config_for cifar10 tight)"
    groups="$(agent_groups_for cifar10)"
    scenario_args stale_burst moderate
    common_args "$config" "rgcp_causal_preflight" 1 "${groups%%|*}" "${groups##*|}"
    COMMON_ARGS+=(--causal-writeback-branch guard "${SCENARIO_ARGS[@]}" --preflight-only)
    PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" "${COMMON_ARGS[@]}"
    exit 0
    ;;
  smoke)
    DATASETS="${SMOKE_DATASETS:-cifar10}"
    BUDGETS="${SMOKE_BUDGETS:-tight}"
    SCENARIOS="${SMOKE_SCENARIOS:-stale_burst unreliable_peer complementary_mismatch}"
    LEVELS="${SMOKE_LEVELS:-moderate}"
    SEEDS="${SMOKE_SEEDS:-1}"
    ;;
  formal) ;;
  *) echo "Usage: $0 {plan|preflight|smoke|formal}" >&2; exit 2 ;;
esac

mkdir -p "$OUTPUT_DIR/logs"

DATASETS="$DATASETS" BUDGETS="$BUDGETS" SCENARIOS="$SCENARIOS" \
LEVELS="$LEVELS" SEEDS="$SEEDS" ACTION="$ACTION" \
DIRICHLET_ALPHA="$DIRICHLET_ALPHA" \
DIRICHLET_MIN_EXAMPLES_PER_CLASS="$DIRICHLET_MIN_EXAMPLES_PER_CLASS" \
python3 - "$OUTPUT_DIR/campaign_manifest.json" <<'PY'
import json
import os
import pathlib
import sys

def words(name):
    return os.environ[name].split()

conditions = []
for dataset in words("DATASETS"):
    for budget in words("BUDGETS"):
        for scenario in words("SCENARIOS"):
            for level in words("LEVELS"):
                for seed in words("SEEDS"):
                    pair_id = (
                        f"rgcp_causal_{dataset}_{budget}_{scenario}_{level}_"
                        f"seed_{seed}"
                    )
                    conditions.append(
                        {
                            "pair_id": pair_id,
                            "dataset": dataset,
                            "budget": budget,
                            "scenario": scenario,
                            "level": level,
                            "seed": int(seed),
                        }
                    )

payload = {
    "schema_version": 1,
    "action": os.environ["ACTION"],
    "dirichlet_alpha_for_stale_and_unreliable": float(
        os.environ["DIRICHLET_ALPHA"]
    ),
    "dirichlet_min_examples_per_class": int(
        os.environ["DIRICHLET_MIN_EXAMPLES_PER_CLASS"]
    ),
    "paired_condition_count": len(conditions),
    "trajectory_count": 2 * len(conditions),
    "conditions": conditions,
}
path = pathlib.Path(sys.argv[1])
if path.is_file():
    existing = json.loads(path.read_text(encoding="utf-8"))
    existing_ids = {
        str(item["pair_id"]) for item in existing.get("conditions", [])
    }
    requested_ids = {str(item["pair_id"]) for item in conditions}
    unexpected = sorted(requested_ids - existing_ids)
    if unexpected:
        raise SystemExit(
            "Existing campaign manifest does not declare requested pairs: "
            + ", ".join(unexpected)
        )
else:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
PY

pending=0
job_index=0
pids=()
labels=()
for dataset in $DATASETS; do
  for budget in $BUDGETS; do
    for scenario in $SCENARIOS; do
      for level in $LEVELS; do
        for seed in $SEEDS; do
          gpu_index=$((job_index % ${#GPU_LIST[@]}))
          gpu="${GPU_LIST[$gpu_index]}"
          job_index=$((job_index + 1))
          run_pair "$dataset" "$budget" "$scenario" "$level" "$seed" "$gpu" &
          pids+=("$!")
          labels+=("$dataset/$budget/$scenario/$level/seed_$seed")
          pending=$((pending + 1))
          if (( pending >= MAX_PARALLEL )); then
            failed=0
            for index in "${!pids[@]}"; do
              wait "${pids[$index]}" || { echo "FAILED: ${labels[$index]}" >&2; failed=1; }
            done
            (( failed == 0 )) || exit 1
            pids=()
            labels=()
            pending=0
          fi
        done
      done
    done
  done
done
if (( pending > 0 )); then
  failed=0
  for index in "${!pids[@]}"; do
    wait "${pids[$index]}" || { echo "FAILED: ${labels[$index]}" >&2; failed=1; }
  done
  (( failed == 0 )) || exit 1
fi

echo "Completed: $OUTPUT_DIR"
