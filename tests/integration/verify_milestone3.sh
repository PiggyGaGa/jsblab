#!/usr/bin/env bash
# CTL-001–003, TST-446–450/454–456, CHG-114/115. User-run verification only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode=${1:-cpu}
case "$mode" in
  cpu|cuda|p1-control|p1-cruise) ;;
  *) echo "Usage: bash tests/integration/verify_milestone3.sh [cpu|cuda|p1-control|p1-cruise]" >&2; exit 2 ;;
esac
mkdir -p outputs/milestone3
JSBLAB_VERIFY_DIR=$(mktemp -d "$(pwd)/outputs/milestone3/$mode.XXXXXX")
export JSBLAB_VERIFY_DIR
printf 'Evidence directory: %s\n' "$JSBLAB_VERIFY_DIR"
git rev-parse HEAD > "$JSBLAB_VERIFY_DIR/git-head.txt"
git status --short > "$JSBLAB_VERIFY_DIR/git-status.txt"

quality_failed=0
run_cuda_task() {
  local task=$1 experiment=$2 steps=$3 envs=$4 updates=$5 label=$6
  local evidence="$JSBLAB_VERIFY_DIR/$experiment"
  local seed policy_report
  local -a runs seeds gates
  mkdir -p "$evidence"
  uv run --locked --no-sync --package jsblab train "$task" \
    --gpu-ids '[0]' --env.scene.num-envs "$envs" --agent.seed 42 \
    --agent.max-iterations "$updates" --agent.num-steps-per-env 24 --agent.run-name "$label" \
    --post-train-eval-steps "$steps" --eval-seed 100 --log-root "$JSBLAB_VERIFY_DIR/rsl_rl" \
    2>&1 | tee "$evidence/train.log"
  runs=("$JSBLAB_VERIFY_DIR/rsl_rl/$experiment/"*_"$label")
  if [[ ${#runs[@]} != 1 || ! -f "${runs[0]}/evaluation.json" ]]; then
    echo "Expected a single $label run with an evaluation report." >&2
    exit 1
  fi
  seeds=(100)
  gates=()
  if [[ "$label" == quality ]]; then
    seeds=(100 101 102)
    gates=(--min-joint 0.8 --min-sustained 0.8 --no-task-terminations)
  fi
  for seed in "${seeds[@]}"; do
    policy_report="${runs[0]}/evaluation.json"
    if [[ "$seed" != 100 ]]; then
      policy_report="$evidence/evaluation-$seed.json"
      uv run --locked --no-sync --package jsblab play "$task" --agent trained \
        --policy-file "${runs[0]}/exported/policy.pt" --device cuda:0 --num-envs 16 \
        --seed "$seed" --steps "$steps" --output "$policy_report" \
        2>&1 | tee "$evidence/evaluation-$seed.log"
    fi
    uv run --locked --no-sync --package jsblab play "$task" \
      --agent baseline --device cuda:0 --num-envs 16 --seed "$seed" --steps "$steps" \
      --output "$evidence/baseline-$seed.json" 2>&1 | tee "$evidence/baseline-$seed.log"
    if uv run --locked --no-sync --package jsblab tests/integration/check_tracking_reports.py \
      "$policy_report" "$evidence/baseline-$seed.json" --mode tracking \
      "${gates[@]}" --output "$evidence/comparison-$seed.json"; then
      printf '%s\t%s\tPassed\n' "$experiment" "$seed" >> "$JSBLAB_VERIFY_DIR/status.tsv"
    else
      printf '%s\t%s\tFailed\n' "$experiment" "$seed" >> "$JSBLAB_VERIFY_DIR/status.tsv"
      quality_failed=1
    fi
  done
}

if [[ "$mode" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
  for suite in test_flight_control test_cruise test_flight_reset test_track_task test_cruise_training test_ported_training; do
    uv run --locked --no-sync --package jsblab -m unittest discover \
      -s tests/integration -p "$suite.py" -v 2>&1 | tee "$JSBLAB_VERIFY_DIR/$suite.log"
  done
elif [[ "$mode" == cuda ]]; then
  run_cuda_task Jsblab-Control-C172P c172p_control 300 256 2 smoke
  run_cuda_task Jsblab-Cruise-Joint-C172P c172p_cruise_joint 300 256 2 smoke
elif [[ "$mode" == p1-control ]]; then
  run_cuda_task Jsblab-Control-C172P c172p_control 300 2048 300 quality
else
  run_cuda_task Jsblab-Cruise-Joint-C172P c172p_cruise_joint 1500 2048 300 quality
fi
if (( quality_failed != 0 )); then
  printf 'Evaluation gate failed. Evidence directory: %s\n' "$JSBLAB_VERIFY_DIR" >&2
  exit 1
fi
printf '%s integration checks passed. Evidence directory: %s\n' "$mode" "$JSBLAB_VERIFY_DIR"
