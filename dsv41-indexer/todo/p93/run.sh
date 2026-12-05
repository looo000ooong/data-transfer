#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --pmu ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--pmu]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
export P92_SOURCE="$project/runs/p92-develop/sources/p92_long_radix8.py"
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    git -C "$project" rev-parse HEAD
    sha256sum "$P92_SOURCE" "$project/runs/p80-develop/sources/p80_live_qresident.py"
    if command -v bisheng >/dev/null; then bisheng --version; fi
    if command -v npu-smi >/dev/null; then npu-smi info || true; fi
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

python "$here/../p91/lower.py" "$P92_SOURCE" "$out/P7-p92.asc" >"$out/P7-lower.log" 2>&1
sha256sum "$out/P7-p92.asc" >"$out/asc.sha256"
python "$here/measure.py" >"$out/P7-a.log" 2>&1
python "$here/measure.py" --reverse >"$out/P7-b.log" 2>&1

if [ "${2:-}" != --pmu ]; then exit 0; fi
status=0
for variant in current_bound p92_bound; do
    launches=1
    if [ "$variant" = current_bound ]; then launches=2; fi
    msprof op --aic-metrics=Memory,PipeUtilization --kernel-name="${TILELANG_KERNEL_NAME:-main_kernel}" \
        --launch-count="$launches" --replay-mode=kernel --output="$out/pmu-$variant" \
        python "$here/measure.py" --profile "$variant" >"$out/pmu-$variant.log" 2>&1 || status=1
done
exit "$status"
