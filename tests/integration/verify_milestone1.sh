#!/usr/bin/env bash
# User-run Milestone 1 acceptance. Each mode writes a fresh evidence directory.
set -euo pipefail

mode=${1:-}
case "$mode" in
    cpu|cuda|isolated) ;;
    *) printf 'Usage: %s {cpu|cuda|isolated}\n' "$0" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/milestone1
output_dir=$(mktemp -d "$(pwd)/outputs/milestone1/$mode.XXXXXX")
native_reference=requirements/test-results/2026-12-12-native-reference-generated.json

printf 'Evidence directory %s\n' "$output_dir"
git rev-parse HEAD > "$output_dir/git-head.txt"
git status --porcelain=v1 > "$output_dir/git-status.txt"

source_manifest() {
    {
        find packages/jsblab/src packages/jsblab/tests packages/jsbsim_torch/src \
            packages/jsbsim_torch/tests packages/jsbsim_torch/tools -type f -name '*.py' -print0
        printf '%s\0' pyproject.toml uv.lock packages/jsblab/pyproject.toml \
            packages/jsbsim_torch/pyproject.toml docs/examples/generic-model.json \
            tests/integration/backend_isolation.py tests/integration/verify_milestone1.sh
    } | sort -z | xargs -0 sha256sum
}

source_manifest > "$output_dir/sources-before.sha256"
printf 'check\tstatus\n' > "$output_dir/status.tsv"
failed=0

record() {
    printf '%s\t%s\n' "$1" "$2" | tee -a "$output_dir/status.tsv"
    if [[ $2 != Passed ]]; then
        failed=1
    fi
}

run_check() {
    local name=$1
    shift
    printf '\n== %s ==\n' "$name"
    if "$@" 2>&1 | tee "$output_dir/$name.log"; then
        record "$name" Passed
    else
        record "$name" Failed
    fi
}

run_backend() {
    local device=$1
    run_check backend-regression uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/verify_generic.py --device "$device" \
        --output-dir "$output_dir/backend-regression"
    # CHG-109, TST-433 includes profiling and batched physics regressions.
    if grep -Eq '^Verification passed: 256 tests;' "$output_dir/backend-regression.log"; then
        record backend-test-count Passed
    else
        record backend-test-count Failed
    fi

    if [[ -f $native_reference ]]; then
        sha256sum "$native_reference" > "$output_dir/native-reference.sha256"
        for dtype in float64 float32; do
            run_check "native-$dtype" uv run --locked --no-sync --package jsbsim-torch \
                -m jsbsim_torch.validation.reference "$native_reference" \
                --device "$device" --dtype "$dtype" --output "$output_dir/native-$dtype.json"
            if [[ $(grep -c '^PASS .*: max_abs_error=' "$output_dir/native-$dtype.log") == 12 ]]; then
                record "native-$dtype-metric-count" Passed
            else
                record "native-$dtype-metric-count" Failed
            fi
        done
        run_check native-reference-unchanged sha256sum --check "$output_dir/native-reference.sha256"
    else
        printf 'Missing archived reference %s. See requirements/20-cuda-native-verification.md.\n' \
            "$native_reference" >&2
        record native-reference Pending
    fi

    run_check benchmark uv run --locked --no-sync --package jsbsim-torch \
        packages/jsbsim_torch/tools/benchmark.py --device "$device" --num-envs 256 \
        --physics-steps 200 --output "$output_dir/benchmark.json"
}

case "$mode" in
    cpu)
        run_check environment-ppo uv run --locked --no-sync --package jsblab \
            packages/jsblab/tests/test_env.py -v
        if grep -Eq '^Ran 18 tests in ' "$output_dir/environment-ppo.log" \
            && grep -Fxq 'OK' "$output_dir/environment-ppo.log"; then
            record environment-test-count Passed
        else
            record environment-test-count Failed
        fi
        run_backend cpu
        ;;
    cuda)
        run_backend "${JSBLAB_ACCEPTANCE_CUDA_DEVICE:-cuda:0}"
        ;;
    isolated)
        run_check isolated-backend uv run --isolated --no-project --with ./packages/jsbsim_torch \
            tests/integration/backend_isolation.py -v
        ;;
esac

source_manifest > "$output_dir/sources-after.sha256"
if cmp -s "$output_dir/sources-before.sha256" "$output_dir/sources-after.sha256"; then
    record sources-unchanged Passed
else
    record sources-unchanged Failed
fi

printf '\nEvidence directory %s\n' "$output_dir"
exit "$failed"
