#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --timing-only ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--timing-only]\n' "$0" >&2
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
    sha256sum "$project/runs/p79-develop/sources/p79_bf16_qresident.py" \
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
print(tilelang.__file__, head, torch.__version__, getattr(torch_npu, "__version__", "unknown"))
assert head == "f31c019d7791c4d5c353ae34cc908ab1a7d7835c", head
print(torch.npu.get_device_properties(0))
PY
} >"$out/environment.log" 2>&1

python "$here/p3.py" --lower "$out" >"$out/P3-lower.log" 2>&1
sha256sum "$out/P3-p79.asc" "$out/P3-p80.asc" >"$out/asc.sha256"
python "$here/p3.py" >"$out/P3-a.log" 2>&1
python "$here/p3.py" --reverse >"$out/P3-b.log" 2>&1
if [ "${2:-}" = --timing-only ]; then exit 0; fi

msprof op --help >"$out/msprof-op-help.txt" 2>&1
status=0
for variant in p79 p80 cann; do
    kernel=${TILELANG_KERNEL_NAME:-main_kernel}
    if [ "$variant" = cann ]; then kernel=${CANN_KERNEL_NAME:-LightningIndexerV2}; fi
    msprof op --aic-metrics=Memory,PipeUtilization --kernel-name="$kernel" \
        --launch-count=1 --replay-mode=kernel --output="$out/pmu-$variant" \
        python "$here/p3.py" --profile "$variant" >"$out/pmu-$variant.log" 2>&1 || status=1
done
exit "$status"
