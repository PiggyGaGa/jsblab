#!/usr/bin/env bash
# User-run unified CPU verification for the XML piston powertrain increment.
# CHG-083/TST-395: editable assets need no fixed SHA256SUMS file.
# CHG-090/TST-402/403: include analytic and XML level trim.
# CHG-109/TST-433 includes profiling and batched physics regressions.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/piston-aircraft
output_dir=$(mktemp -d "$(pwd)/outputs/piston-aircraft/cpu.XXXXXX")
printf 'Evidence directory %s\n' "$output_dir"
printf 'check\tstatus\n' > "$output_dir/status.tsv"
git rev-parse HEAD > "$output_dir/git-head.txt"

source_manifest() {
    {
        find packages/jsblab/src packages/jsbsim_torch/src packages/jsbsim_torch/tests \
            packages/jsbsim_torch/tools tests/integration -type f -name '*.py' -print0
        printf '%s\0' pyproject.toml uv.lock packages/jsblab/pyproject.toml \
            packages/jsbsim_torch/pyproject.toml tests/integration/verify_piston_aircraft.sh
        for root in packages/jsblab/src/jsblab/asset_zoo thirdparty/jsbsim; do
            printf '%s\0' "$root/aircraft/c172p/c172p.xml" \
                "$root/engine/eng_io320.xml" "$root/engine/prop_75in2f.xml"
        done
        printf '%s\0' packages/jsblab/src/jsblab/asset_zoo/aircraft_catalog.json \
            packages/jsblab/src/jsblab/asset_zoo/aircraft/{c172p,c172r}/model.xml \
            packages/jsblab/src/jsblab/asset_zoo/aircraft/c172r/c172r.xml \
            packages/jsblab/src/jsblab/asset_zoo/engine/{engIO360C.xml,prop_Clark_Y7570.xml}
    } | sort -z | xargs -0 sha256sum
}

failed=0
record() {
    printf '%s\t%s\n' "$1" "$2" | tee -a "$output_dir/status.tsv"
    if [[ $2 != Passed ]]; then
        failed=1
    fi
}

source_manifest > "$output_dir/sources-before.sha256"

if uv run --locked --no-sync --package jsblab -m unittest discover \
    -s tests/integration -p 'test_*aircraft*.py' -v 2>&1 | tee "$output_dir/aircraft-integration.log" \
    && grep -Eq '^Ran 32 tests in ' "$output_dir/aircraft-integration.log" \
    && grep -Fxq 'OK' "$output_dir/aircraft-integration.log"; then
    record aircraft-integration Passed
else
    record aircraft-integration Failed
fi

if uv run --locked --no-sync --package jsbsim-torch \
    packages/jsbsim_torch/tools/verify_generic.py --device cpu \
    --output-dir "$output_dir/backend-regression" 2>&1 | tee "$output_dir/backend-regression.log" \
    && grep -Eq '^Verification passed: 256 tests;' "$output_dir/backend-regression.log"; then
    record backend-regression Passed
else
    record backend-regression Failed
fi

source_manifest > "$output_dir/sources-after.sha256"
if cmp -s "$output_dir/sources-before.sha256" "$output_dir/sources-after.sha256"; then
    record sources-unchanged Passed
else
    record sources-unchanged Failed
fi

printf '\nEvidence directory %s\n' "$output_dir"
exit "$failed"
