#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --full ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--full]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

base=p70_p2_n256_stage3
candidate=p80_live_qresident
python "$here/build.py" "$out/sources"
sha256sum "$out/sources/"*.py >"$out/sources.sha256"

for shape in P2 P3; do
    python "$here/lower.py" "$out/sources/$candidate.py" "$shape" "$out/$shape.asc" >"$out/$shape-lower.log" 2>&1
    python "$here/../p49/edge.py" "$out/sources/$candidate.py" "$shape" \
        --extra-edges 0 0 0 0 0 0 0 0 1 127 128 129 511 512 513 2047 2048 >"$out/$shape-edge.log" 2>&1
    python "$here/../p76/check_signed.py" "$out/sources/$candidate.py" "$shape" >"$out/$shape-signed.log" 2>&1
done

for trial in a b; do
    python "$here/../p40/validate.py" "$out/sources" P2 "$base" p76_exact_radix "$candidate" \
        --paired-cann >"$out/P2-$trial.log" 2>&1
    python "$here/../p40/validate.py" "$out/sources" P3 "$base" p79_bf16_qresident "$candidate" \
        --paired-cann >"$out/P3-$trial.log" 2>&1
done

if [ "${2:-}" = --full ]; then
    for shape in P1 P4 P5 P6 P7 P8; do
        python "$here/../p40/validate.py" "$out/sources" "$shape" "$base" "$candidate" \
            --paired-cann >"$out/$shape.log" 2>&1
    done
fi
