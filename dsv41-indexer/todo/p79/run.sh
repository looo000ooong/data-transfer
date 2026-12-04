#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf 'Usage: bash %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

python "$here/build.py" "$out/sources"
sha256sum "$out/sources/"*.py >"$out/sources.sha256"
PYTHONPATH="$out/sources:${PYTHONPATH:-}" python - "$out/P3.asc" >"$out/lower.log" 2>&1 <<'PY'
from pathlib import Path
import sys

import tilelang
from p79_bf16_qresident import prefill_kernel

print(tilelang.__file__, flush=True)
artifact = tilelang.lower(prefill_kernel(4, 2048, 2048, 1, 512, 28), target="ascend")
Path(sys.argv[1]).write_text(artifact.kernel_source, encoding="utf-8")
PY
sha256sum "$out/P3.asc" >"$out/asc.sha256"

for trial in a b; do
    python "$here/../p40/validate.py" "$out/sources" P3 \
        p70_p2_n256_stage3 p76_exact_radix p79_bf16_qresident --paired-cann >"$out/P3-$trial.log" 2>&1
done
