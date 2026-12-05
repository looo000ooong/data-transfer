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
export TILELANG_CACHE_DIR P91_SOURCE P92_SOURCE
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
P91_SOURCE="$out/sources/p91_long_sharded.py"
P92_SOURCE="$out/sources/p92_long_radix8.py"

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

python "$here/check_radix8.py" >"$out/cpu-radix8.log" 2>&1
python "$here/build.py" "$out/sources"
sha256sum "$P91_SOURCE" "$P92_SOURCE" "$here/indexer_fwd_v41.py" >"$out/sources.sha256"
python "$here/../p91/lower.py" "$P92_SOURCE" "$out/P7.asc" >"$out/P7-lower.log" 2>&1
python "$here/micro.py" "$out/sources" --lower "$out" >"$out/4K-lower.log" 2>&1
sha256sum "$out/P7.asc" "$out"/4K-*.asc >"$out/asc.sha256"
python "$here/micro.py" "$out/sources" >"$out/4K-paired.log" 2>&1
python "$here/measure.py" P7 >"$out/P7-a.log" 2>&1
python "$here/measure.py" P7 --reverse >"$out/P7-b.log" 2>&1
if [ "${2:-}" = --full ]; then
    for shape in P6 P8; do
        python "$here/measure.py" "$shape" >"$out/$shape-a.log" 2>&1
        python "$here/measure.py" "$shape" --reverse >"$out/$shape-b.log" 2>&1
    done
    for shape in P1 P2 P3 P4 P5; do
        python "$here/measure.py" "$shape" >"$out/$shape.log" 2>&1
    done
fi
