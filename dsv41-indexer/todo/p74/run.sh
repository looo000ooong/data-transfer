#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf 'Usage: bash %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

todo=$(cd -- "$(dirname -- "$0")/.." && pwd)
project=$(cd -- "$todo/.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
base=p70_p2_n256_stage3
sources="$project/runs/p71-develop/sources"
source_file="$sources/$base.py"
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

{
    date --iso-8601=seconds
    printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    sha256sum "$source_file"
    if command -v bisheng >/dev/null; then bisheng --version; fi
    python - <<'PY'
from pathlib import Path
import subprocess
import sys

import tilelang

module = Path(tilelang.__file__).resolve()
print('Python:', sys.executable)
print('TileLang:', module)
subprocess.run(['git', '-C', str(module.parent), 'rev-parse', 'HEAD'], check=False)
libraries = {
    Path(line.split(maxsplit=5)[-1])
    for line in Path('/proc/self/maps').read_text().splitlines()
    if any(name in line for name in ('libtilelang.so', 'libtvm_compiler.so'))
}
for path in sorted(libraries):
    if path.is_file():
        subprocess.run(['sha256sum', str(path)], check=True)
PY
} >"$out/build.log" 2>&1

for shape in P3 P2; do
    python "$todo/p49/lower.py" "$source_file" "$out/$shape.asc" --blk-n 256 >"$out/lower-$shape.log" 2>&1
done

python "$todo/p40/validate.py" "$sources" P3 "$base" --paired-cann >"$out/P3-a.log" 2>&1
python "$todo/p40/validate.py" "$sources" P3 "$base" --paired-cann >"$out/P3-b.log" 2>&1
for shape in P2 P3; do
    python "$todo/p49/edge.py" "$source_file" "$shape" \
        --extra-edges 0 0 0 0 0 0 0 1 255 256 257 511 512 513 2047 2048 \
        >"$out/$shape-edge.log" 2>&1
done
for shape in P1 P2 P4 P5 P6 P7 P8; do
    python "$todo/p40/validate.py" "$sources" "$shape" "$base" --paired-cann >"$out/$shape.log" 2>&1
done
printf 'Results: %s\n' "$out"
