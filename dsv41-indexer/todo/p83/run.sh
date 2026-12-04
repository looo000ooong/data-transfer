#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --full ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--full]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    sha256sum "$here/p83_decode.py" "$here/../p82/p82_decode.py" \
        "$project/runs/p80-develop/sources/p80_live_qresident.py"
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
print(tilelang.__file__, head, torch.__version__, torch_npu.__version__)
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

status=0
if python "$here/lower.py" "$out/P5.asc" >"$out/P5-lower.log" 2>&1; then
    sha256sum "$out/P5.asc" >"$out/asc.sha256"
    python "$here/measure.py" P5 >"$out/P5-a.log" 2>&1 &&
        python "$here/measure.py" P5 --reverse >"$out/P5-b.log" 2>&1 || status=1
else
    status=1
fi

# CANN shifted in the p82 regression. Retest both shapes on this same device.
for shape in P3 P4; do
    python "$here/measure.py" "$shape" >"$out/$shape-a.log" 2>&1 &&
        python "$here/measure.py" "$shape" --reverse >"$out/$shape-b.log" 2>&1 || status=1
done

if [ "$status" -eq 0 ] && [ "${2:-}" = --full ]; then
    for shape in P1 P2 P6 P7 P8; do
        python "$here/measure.py" "$shape" >"$out/$shape.log" 2>&1
    done
fi
exit "$status"
