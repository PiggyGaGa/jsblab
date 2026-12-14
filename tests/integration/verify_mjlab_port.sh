#!/usr/bin/env bash
# SCP-023, ENV-015–017, TST-359–363/394, CHG-060/082. User-run checks only.
set -euo pipefail
mode=${1:-core}
case "$mode" in core|smoke) ;; *) printf 'Usage: %s {core|smoke}\n' "$0" >&2; exit 2;; esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/mjlab-port
output_dir=$(mktemp -d "$(pwd)/outputs/mjlab-port/$mode.XXXXXX")
export JSBLAB_VERIFY_DIR="$output_dir"
printf 'Evidence directory: %s\n' "$output_dir"
printf 'check\tstatus\n' > "$output_dir/status.tsv"
git rev-parse HEAD > "$output_dir/git-head.txt"
find packages/jsblab/src tests/integration packages/jsblab/tests -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$output_dir/sources.sha256"
uv tree --locked --package jsblab > "$output_dir/dependencies.txt"
run_check() {
    local name=$1
    shift
    if "$@" 2>&1 | tee "$output_dir/$name.log"; then
        printf '%s\tPassed\n' "$name" >> "$output_dir/status.tsv"
    else
        printf '%s\tFailed\n' "$name" >> "$output_dir/status.tsv"
        return 1
    fi
}
run_check environment uv run --locked --package jsblab packages/jsblab/tests/test_env.py -v
run_check environment-count rg -q '^Ran 18 tests in ' "$output_dir/environment.log"
run_check cli-registry uv run --locked --package jsblab -m unittest discover -s tests/integration -p 'test_train_cli.py' -v
run_check cli-count rg -q '^Ran 3 tests in ' "$output_dir/cli-registry.log"
run_check flight-task uv run --locked --package jsblab -m unittest discover -s tests/integration -p 'test_track_task.py' -v
run_check task-count rg -q '^Ran 4 tests in ' "$output_dir/flight-task.log"
if [[ $mode == smoke ]]; then
    run_check training uv run --locked --package jsblab -m unittest discover -s tests/integration -p 'test_ported_training.py' -v
    run_check training-count rg -q '^Ran 1 test in ' "$output_dir/training.log"
fi
find packages/jsblab/src tests/integration packages/jsblab/tests -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$output_dir/sources-after.sha256"
run_check sources-unchanged cmp "$output_dir/sources.sha256" "$output_dir/sources-after.sha256"
printf 'Evidence directory: %s\n' "$output_dir"
