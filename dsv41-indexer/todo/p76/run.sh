#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --full ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--full]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
base=p70_p2_n256_stage3
candidate=p76_exact_radix
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

python "$here/build.py" "$out/sources"
sha256sum "$out/sources/"*.py >"$out/sources.sha256"
for shape in P3 P2; do
    python "$here/../p49/lower.py" "$out/sources/$candidate.py" "$shape" "$out/$shape.asc" --blk-n 256 \
        >"$out/$shape-lower.log" 2>&1
done
for shape in P3 P2; do
    python "$here/check_signed.py" "$out/sources/$candidate.py" "$shape" >"$out/$shape-signed.log" 2>&1
done
python "$here/../p40/validate.py" "$out/sources" P3 "$base" "$candidate" --paired-cann >"$out/P3-a.log" 2>&1
python "$here/../p40/validate.py" "$out/sources" P3 "$candidate" "$base" --paired-cann >"$out/P3-b.log" 2>&1

if [ "${2:-}" = --full ]; then
    for shape in P2 P3; do
        python "$here/../p49/edge.py" "$out/sources/$candidate.py" "$shape" \
            --extra-edges 0 0 0 0 0 0 0 1 255 256 257 511 512 513 2047 2048 >"$out/$shape-edge.log" 2>&1
    done
    for shape in P1 P2 P4 P5 P6 P7 P8; do
        python "$here/../p40/validate.py" "$out/sources" "$shape" "$base" "$candidate" --paired-cann \
            >"$out/$shape.log" 2>&1
    done
fi
