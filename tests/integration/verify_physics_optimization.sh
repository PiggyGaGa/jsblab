#!/usr/bin/env bash
# PRF-006–008, VIS-031/032, TST-439–444, CHG-111/112. User-run unified acceptance.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mode=${1:-all}
case "$mode" in
    cpu|cuda|all) ;;
    *) printf 'Usage: %s {cpu|cuda|all} [heading_checkpoint]\n' "$0" >&2; exit 2 ;;
esac
checkpoint=${2:-logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/model_299.pt}
gpu_batch=${JSBLAB_PHYSICS_GPU_BATCH:-2048}
mkdir -p outputs/physics-optimization
out=$(mktemp -d "$(pwd)/outputs/physics-optimization/$mode.XXXXXX")
printf 'Evidence directory %s\n' "$out"
printf 'check\tstatus\n' > "$out/status.tsv"
git rev-parse HEAD > "$out/git-head.txt"
git status --short > "$out/git-status.txt"
if [[ -f $checkpoint ]]; then
    sha256sum "$checkpoint" > "$out/checkpoint.sha256"
fi
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
failed=0
source_manifest() {
    find packages/jsblab/src packages/jsbsim_torch/src packages/jsbsim_torch/tests tests/integration \
        -type f \( -name '*.py' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha256sum
    sha256sum uv.lock pyproject.toml packages/jsbsim_torch/pyproject.toml packages/jsblab/pyproject.toml
    sha256sum packages/jsblab/src/jsblab/asset_zoo/aircraft/c172p/{model,c172p}.xml \
        packages/jsblab/src/jsblab/asset_zoo/engine/{eng_io320,prop_75in2f}.xml
}
source_manifest > "$out/sources-before.sha256"
run_check() {
    local name=$1
    shift
    if "$@" 2>&1 | tee "$out/$name.log"; then
        printf '%s\tPassed\n' "$name" >> "$out/status.tsv"
    else
        printf '%s\tFailed\n' "$name" >> "$out/status.tsv"
        failed=1
    fi
}
profile() {
    local device=$1
    local batch=$2
    local physics_mode=$3
    local report=$4
    local options=()
    if [[ $physics_mode != auto ]]; then
        options=(--physics-mode "$physics_mode")
    fi
    uv run --locked --no-sync --package jsblab play Jsblab-Heading-C172P \
        --agent trained --checkpoint-file "$checkpoint" --device "$device" \
        --num-envs "$batch" --seed 100 --steps 15 --physics-warmup-steps 5 \
        --physics-profile-steps 10 "${options[@]}" --output "$report"
}
check_auto() {
    local expected=$1
    local playback=$2
    local training=$3
    uv run --locked --no-sync --package jsblab python -c '
import json, sys
from pathlib import Path
expected, playback, training = sys.argv[1:]
runs = list(Path(training).glob("*/*/run.json"))
assert len(runs) == 1, runs
assert list(runs[0].parent.glob("model_*.pt"))
assert (runs[0].parent / "exported" / "policy.pt").is_file()
for path in (Path(playback), runs[0]):
    report = json.loads(path.read_text())
    execution = report["physics_execution"]
    assert report["physics_mode_requested"] == "auto", execution
    assert report["physics_mode"] == expected, execution
    assert execution["requested_mode"] == "auto", execution
    assert execution["effective_mode"] == expected, execution
    assert not execution["fallbacks"], execution
    print(path, execution)
' "$expected" "$playback" "$training"
}
if [[ $mode == cpu || $mode == all ]]; then
    run_check cpu-backend env CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/verify_generic.py --device cpu --output-dir "$out/backend-cpu"
    run_check cpu-compiler env CUDA_VISIBLE_DEVICES="" JSBSIM_TORCH_TEST_DEVICE=cpu \
        uv run --locked --no-sync --package jsblab tests/integration/verify_compiled_physics.py
    run_check viewer-regression bash tests/integration/verify_flight_viewer.sh
    run_check train-cli uv run --locked --no-sync --package jsblab \
        -m unittest discover -s tests/integration -p test_train_cli.py -v
    run_check cruise-regression bash tests/integration/verify_cruise.sh
    run_check ported-training uv run --locked --no-sync --package jsblab \
        -m unittest discover -s tests/integration -p test_ported_training.py -v
    run_check cpu-eager profile cpu 4 eager "$out/cpu-eager.json"
    run_check cpu-compiled profile cpu 4 compiled "$out/cpu-compiled.json"
    run_check cpu-auto profile cpu 4 auto "$out/cpu-auto.json"
    run_check train-auto-cpu env CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync --package jsblab \
        train Jsblab-Cruise-C172P --gpu-ids None --env.scene.num-envs 4 \
        --agent.seed 42 --agent.max-iterations 1 --agent.num-steps-per-env 4 \
        --post-train-eval-steps 0 --agent.run-name auto --log-root "$out/train-auto-cpu"
    run_check cpu-auto-selection check_auto compiled "$out/cpu-auto.json" "$out/train-auto-cpu"
    run_check cpu-time-budget uv run --locked --no-sync --package jsblab python -c '
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
p = r["physics_breakdown"]
print("Mean physics ms:", p["mean_ms"], "P95:", p["p95_ms"])
sys.exit(0 if p["complete"] and p["mean_ms"] <= 120 else 1)
' "$out/cpu-auto.json"
fi
if [[ $mode == cuda || $mode == all ]]; then
    run_check cuda-backend uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/verify_generic.py --device cuda --output-dir "$out/backend-cuda"
    run_check cuda-compiler env JSBSIM_TORCH_TEST_DEVICE=cuda:0 \
        uv run --locked --no-sync --package jsblab tests/integration/verify_compiled_physics.py
    for physics_mode in eager compiled cuda-graph auto; do
        train_options=()
        if [[ $physics_mode != auto ]]; then
            train_options=(--physics-mode "$physics_mode")
        fi
        run_check "cuda-$physics_mode" profile cuda:0 "$gpu_batch" "$physics_mode" "$out/cuda-$physics_mode.json"
        run_check "train-$physics_mode" uv run --locked --no-sync --package jsblab train Jsblab-Cruise-C172P \
            --gpu-ids '[0]' --env.scene.num-envs "$gpu_batch" --agent.seed 42 \
            --agent.max-iterations 2 --agent.num-steps-per-env 24 --agent.run-name physics \
            --post-train-eval-steps 0 "${train_options[@]}" --log-root "$out/train-$physics_mode"
    done
    run_check cuda-auto-selection check_auto cuda-graph "$out/cuda-auto.json" "$out/train-auto"
fi
source_manifest > "$out/sources-after.sha256"
run_check sources-unchanged cmp "$out/sources-before.sha256" "$out/sources-after.sha256"
printf 'Evidence directory %s\n' "$out"
if (( failed != 0 )); then
    printf 'overall\tFailed\n' >> "$out/status.tsv"
    exit 1
fi
printf 'overall\tPassed\n' >> "$out/status.tsv"
