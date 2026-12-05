#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf 'Usage: bash %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
cd "$project"
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    git rev-parse HEAD
    if command -v bisheng >/dev/null; then bisheng --version; fi
    python - <<'PY'
from pathlib import Path
import subprocess

import tilelang
import torch
import torch_npu

root = Path(tilelang.__file__).resolve().parents[1]
head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
print(tilelang.__file__, head, torch.__version__, getattr(torch_npu, "__version__", "unknown"))
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

sha256sum delivery/indexer_topk.py runs/p90-develop/indexer_fwd_v41.py \
    runs/p90-develop/sources/p90_radix7.py runs/p80-develop/sources/p80_live_qresident.py \
    todo/p82/p82_decode.py todo/p83/p83_decode.py >"$out/sources.sha256"
python "$here/lower.py" "$out/asc" >"$out/lower.log" 2>&1
(cd "$out" && sha256sum asc/*.asc) >"$out/asc.sha256"

python "$here/measure.py" P3 --cann-only >"$out/P3-cann-only.log" 2>&1
for shape in P1 P2 P3 P4 P5 P6 P7 P8; do
    python "$here/measure.py" "$shape" >"$out/$shape-a.log" 2>&1
    python "$here/measure.py" "$shape" --reverse >"$out/$shape-b.log" 2>&1
done
