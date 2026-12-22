#!/usr/bin/env bash
# User-run verification after completing the Milestone 2 development increment.
set -euo pipefail

mode=${1:-}
case "$mode" in
    smoke|full) ;;
    *) printf 'Usage: %s {smoke|full}\n' "$0" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/milestone2
output_dir=$(mktemp -d "$(pwd)/outputs/milestone2/$mode.XXXXXX")
printf 'Evidence directory %s\n' "$output_dir"
printf 'check\tstatus\n' > "$output_dir/status.tsv"
git rev-parse HEAD > "$output_dir/git-head.txt"

failed=0
run_check() {
    local name=$1
    shift
    if "$@" 2>&1 | tee "$output_dir/$name.log"; then
        printf '%s\tPassed\n' "$name" | tee -a "$output_dir/status.tsv"
    else
        printf '%s\tFailed\n' "$name" | tee -a "$output_dir/status.tsv"
        failed=1
        return 1
    fi
}

if ! run_check aircraft-and-backend bash tests/integration/verify_piston_aircraft.sh; then
    printf 'Tracking training requires the aircraft integration and backend checks to pass.\n' >&2
    exit 1
fi
run_check framework bash tests/integration/verify_mjlab_port.sh core

if [[ $mode == smoke ]]; then
    device=${JSBLAB_M2_DEVICE:-cpu}
    num_envs=8
    iterations=2
    rollout=4
    evaluation_steps=8
    evaluation_envs=4
else
    run_check native-reference uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/export_reference.py --aircraft c172p \
        --output "$output_dir/native-c172p.json" --work-root "$output_dir/native-build"
    run_check native-comparison uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/compare_c172_trace.py "$output_dir/native-c172p.json" \
        --output "$output_dir/native-comparison.json"
    device=${JSBLAB_M2_DEVICE:-cuda:0}
    num_envs=${JSBLAB_M2_ENVS:-256}
    iterations=${JSBLAB_M2_ITERATIONS:-300}
    rollout=24
    evaluation_steps=299
    evaluation_envs=16
fi

trainer=(uv run --locked --no-sync --package jsblab -m jsblab.scripts.train)
player=(uv run --locked --no-sync --package jsblab -m jsblab.scripts.play)
case "$device" in
    cpu) gpu_ids=None ;;
    cuda|cuda:*) gpu_index=${device#cuda:}; [[ $gpu_index == cuda ]] && gpu_index=0; gpu_ids="[$gpu_index]" ;;
    *) printf 'Unsupported device %s\n' "$device" >&2; exit 2 ;;
esac
settings=(--gpu-ids "$gpu_ids" --env.scene.num-envs "$num_envs" --agent.num-steps-per-env "$rollout" --physics-mode eager)
run_check train "${trainer[@]}" Jsblab-Heading-C172P --log-root "$output_dir/training" \
    --agent.run-name initial "${settings[@]}" --agent.max-iterations "$iterations" --agent.save-interval 1
training_run=$(find "$output_dir/training/c172p_track" -mindepth 1 -maxdepth 1 -type d -print -quit)
checkpoint="$training_run/model_$((iterations - 1)).pt"
run_check inference "${player[@]}" Jsblab-Heading-C172P --checkpoint-file "$checkpoint" \
    --device "$device" --num-envs "$evaluation_envs" --steps "$evaluation_steps" --episode-length-s 59.8 --physics-mode eager --output "$output_dir/evaluation.json"
run_check export-inference "${player[@]}" Jsblab-Heading-C172P --policy-file "$training_run/exported/policy.pt" \
    --device "$device" --num-envs "$evaluation_envs" --steps "$evaluation_steps" --episode-length-s 59.8 --physics-mode eager --output "$output_dir/export-evaluation.json"
run_check baseline "${player[@]}" Jsblab-Heading-C172P --agent zero \
    --device "$device" --num-envs "$evaluation_envs" --steps "$evaluation_steps" --episode-length-s 59.8 --physics-mode eager --output "$output_dir/baseline.json"
if [[ $mode == full ]]; then
    run_check tracking-improvement uv run --locked --no-sync --package jsblab \
        tests/integration/check_tracking_reports.py "$output_dir/evaluation.json" "$output_dir/baseline.json" \
        --output "$output_dir/tracking-comparison.json"
fi
run_check resume "${trainer[@]}" Jsblab-Heading-C172P --log-root "$output_dir/training" \
    --agent.run-name resumed --agent.resume True --agent.load-run "$(basename "$training_run")" \
    "${settings[@]}" --agent.max-iterations 1
printf '\nEvidence directory %s\n' "$output_dir"
exit "$failed"
