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
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    git -C "$project" rev-parse HEAD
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
print(tilelang.__file__, head, torch.__version__)
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

python "$here/../p88/build.py" "$out/sources"
cmp "$out/sources/p88_hist_quota.py" "$project/runs/p88-develop/sources/p88_hist_quota.py"
sha256sum "$here/indexer_fwd_v41.py" "$out/sources/p88_hist_quota.py" >"$out/sources.sha256"
python "$here/../p88/lower.py" "$out/sources" "$out" >"$out/P3-lower.log" 2>&1
sha256sum "$out/P3-p88_hist_quota.asc" >"$out/asc.sha256"

candidate="$here/indexer_fwd_v41.py"
python "$here/measure.py" P3 >"$out/P3-a.log" 2>&1
python "$here/measure.py" P3 --reverse >"$out/P3-b.log" 2>&1
python "$here/../p49/edge.py" "$candidate" P3 --extra-edges 0 0 0 0 0 0 0 0 127 128 129 255 256 257 \
    >"$out/P3-edge.log" 2>&1
python "$here/../p76/check_signed.py" "$candidate" P3 >"$out/P3-signed.log" 2>&1
python "$here/../p87/check_bucket.py" "$candidate" >"$out/P3-bucket.log" 2>&1
for shape in P1 P2 P4 P5 P6 P7 P8; do
    python "$here/measure.py" "$shape" >"$out/$shape.log" 2>&1
done
