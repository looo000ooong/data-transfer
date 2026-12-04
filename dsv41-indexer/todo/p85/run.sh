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
export TILELANG_CACHE_DIR
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")

{
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    git -C "$project" rev-parse HEAD
    sha256sum "$project/runs/p80-develop/sources/p80_live_qresident.py"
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
print(tilelang.__file__, head, torch.__version__, getattr(torch_npu, "__version__", "unknown"))
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

python "$here/build.py" "$out/sources"
sha256sum "$out/sources/"*.py >"$out/sources.sha256"
python "$here/lower.py" "$out/sources" "$out" >"$out/P3-lower.log" 2>&1
sha256sum "$out/"*.asc >"$out/asc.sha256"
python "$here/measure.py" "$out/sources" >"$out/P3-a.log" 2>&1
python "$here/measure.py" "$out/sources" --reverse >"$out/P3-b.log" 2>&1
for variant in n128_single n256_single; do
    source="$out/sources/$variant.py"
    python "$here/../p49/edge.py" "$source" P3 --extra-edges 0 0 0 0 0 0 0 0 127 128 129 255 256 257 \
        >"$out/$variant-edge.log" 2>&1
    python "$here/../p76/check_signed.py" "$source" P3 >"$out/$variant-signed.log" 2>&1
done

if [ "${2:-}" != --pmu ]; then exit 0; fi
status=0
for variant in p80 n128_single n256_single; do
    msprof op --aic-metrics=Memory,PipeUtilization --kernel-name="${TILELANG_KERNEL_NAME:-main_kernel}" \
        --launch-count=1 --replay-mode=kernel --output="$out/pmu-$variant" \
        python "$here/measure.py" "$out/sources" --profile "$variant" >"$out/pmu-$variant.log" 2>&1 || status=1
done
exit "$status"
