#!/usr/bin/env bash
# VIS-001–015, TST-372–388/398/399, CHG-072/073/076/077/085/086. User-run CPU checks.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export JSBSIM_TORCH_TEST_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
mkdir -p outputs/flight-viewer
output_dir=$(mktemp -d "$(pwd)/outputs/flight-viewer/cpu.XXXXXX")
printf 'Evidence directory: %s\n' "$output_dir"
export JSBLAB_VERIFY_DIR="$output_dir"
printf 'check\tstatus\n' > "$output_dir/status.tsv"
trap 'result=$?; if (( result != 0 )); then printf "overall\tFailed\n" >> "$output_dir/status.tsv"; fi; printf "Evidence directory: %s\n" "$output_dir"' EXIT
git rev-parse HEAD > "$output_dir/git-head.txt"
git status --short > "$output_dir/git-status.txt"
source_manifest() {
    find packages/jsblab/src packages/jsbsim_torch/src tests/integration packages/jsbsim_torch/tests -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum
    sha256sum pyproject.toml packages/jsblab/pyproject.toml packages/jsbsim_torch/pyproject.toml uv.lock
    sha256sum packages/jsblab/src/jsblab/asset_zoo/aircraft_catalog.json packages/jsblab/src/jsblab/asset_zoo/aircraft/{c172p,c172r}/model.xml
    find packages/jsblab/src/jsblab/asset_zoo/aircraft/c172p/Models -type f -print0 | sort -z | xargs -0 sha256sum
}
source_manifest > "$output_dir/sources.sha256"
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
run_check backend-state uv run --locked --package jsblab --extra viewer -m unittest discover -s packages/jsbsim_torch/tests -p test_simulation.py -v
run_check visual-assets uv run --locked --package jsblab --extra viewer -m unittest discover -s tests/integration -p test_visual_assets.py -v
run_check viewer uv run --locked --package jsblab --extra viewer -m unittest discover -s tests/integration -p test_flight_viewer.py -v
run_check flight-panel uv run --locked --package jsblab --extra viewer -m unittest discover -s tests/integration -p test_flight_panel.py -v
run_check flight-display uv run --locked --package jsblab --extra viewer -m unittest discover -s tests/integration -p test_flight_display.py -v
run_check spatial-trajectory uv run --locked --package jsblab --extra viewer -m unittest discover -s tests/integration -p test_spatial_trajectory.py -v
run_check headless-play uv run --locked --package jsblab --extra viewer play Jsblab-Heading-C172P --agent zero --viewer none --device cpu --num-envs 2 --steps 2 --seed 100 --output "$output_dir/headless-evaluation.json"
uv pip freeze > "$output_dir/installed-packages.txt"
source_manifest > "$output_dir/sources-after.sha256"
run_check sources-unchanged cmp "$output_dir/sources.sha256" "$output_dir/sources-after.sha256"
printf 'overall\tPassed\n' >> "$output_dir/status.tsv"
