#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --pr33 ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--pr33]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}" >"$out/environment.log"
if command -v bisheng >/dev/null; then bisheng --version >>"$out/environment.log" 2>&1; fi
python - <<'PY' >>"$out/environment.log" 2>&1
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
python "$here/long_p7.py" >"$out/P7-public.log" 2>&1
if [ "${2:-}" = --pr33 ]; then
    bash "$here/../p81/run.sh" "$out/pr33" --long
fi
