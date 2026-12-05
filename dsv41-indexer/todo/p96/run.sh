#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    printf 'Usage: bash %s OUTPUT_DIR [--full] [--pmu]\n' "$0" >&2
    exit 2
fi
full=0
pmu=0
for arg in "${@:2}"; do
    case "$arg" in
        --full) full=1 ;;
        --pmu) pmu=1 ;;
        *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;;
    esac
done

here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
export TILELANG_CACHE_DIR P91_SOURCE P92_SOURCE
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
P91_SOURCE="$project/runs/p92-develop/sources/p92_long_radix8.py"
P92_SOURCE="$out/sources/p96_pr33_exact.py"

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    git -C "$project" rev-parse HEAD
    if command -v bisheng >/dev/null; then bisheng --version; fi
    python - <<'PY'
from pathlib import Path
import subprocess

import tilelang
import torch
import torch_npu

root = Path(tilelang.__file__).resolve().parents[1]
head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
print(tilelang.__file__, head)
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

python "$here/check_exact.py" >"$out/cpu-exact.log" 2>&1
python "$here/build.py" "$out/sources"
sha256sum "$P91_SOURCE" "$P92_SOURCE" "$here/../p92/indexer_fwd_v41.py" >"$out/sources.sha256"
python "$here/../p91/lower.py" "$P92_SOURCE" "$out/P7.asc" >"$out/P7-lower.log" 2>&1
sha256sum "$out/P7.asc" >"$out/asc.sha256"
python "$here/measure.py" P7 >"$out/P7-a.log" 2>&1
python "$here/measure.py" P7 --reverse >"$out/P7-b.log" 2>&1
if [ "$full" -eq 1 ]; then
    for shape in P6 P8; do
        python "$here/measure.py" "$shape" >"$out/$shape-a.log" 2>&1
        python "$here/measure.py" "$shape" --reverse >"$out/$shape-b.log" 2>&1
    done
    for shape in P1 P2 P3 P4 P5; do
        python "$here/measure.py" "$shape" >"$out/$shape.log" 2>&1
    done
fi

if [ "$pmu" -eq 1 ]; then
    status=0
    for variant in p92 p96; do
        profile_source="$P92_SOURCE"
        if [ "$variant" = p92 ]; then profile_source="$P91_SOURCE"; fi
        P92_SOURCE="$profile_source" msprof op --aic-metrics=Memory,PipeUtilization \
            --kernel-name="${TILELANG_KERNEL_NAME:-main_kernel}" --launch-count=1 --replay-mode=kernel \
            --output="$out/pmu-$variant" python "$here/../p93/measure.py" --profile p92_bound \
            >"$out/pmu-$variant.log" 2>&1 || status=1
    done
    exit "$status"
fi