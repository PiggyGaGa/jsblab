#!/usr/bin/env bash
# ENV-021/022/023, TST-424–426, CHG-107. User-run CPU checks only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/cruise
JSBLAB_VERIFY_DIR=$(mktemp -d "$(pwd)/outputs/cruise/cpu.XXXXXX")
export JSBLAB_VERIFY_DIR CUDA_VISIBLE_DEVICES=""
printf 'Evidence directory: %s\n' "$JSBLAB_VERIFY_DIR"
git rev-parse HEAD > "$JSBLAB_VERIFY_DIR/git-head.txt"
git status --short > "$JSBLAB_VERIFY_DIR/git-status.txt"
for test in test_cruise test_flight_reset test_track_task test_cruise_training; do
  uv run --locked --package jsblab -m unittest discover \
    -s tests/integration -p "$test.py" -v 2>&1 | tee "$JSBLAB_VERIFY_DIR/$test.log"
done
printf 'CPU checks passed. Evidence directory: %s\n' "$JSBLAB_VERIFY_DIR"
