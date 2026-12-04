#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" -eq 2 ] && [ "$2" != --long ]; }; then
    printf 'Usage: bash %s OUTPUT_DIR [--long]\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$here/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
pin=7fbf0b36403fc56eb9c1998a8e1fb278a1820bd7
checkout=${PR33_CHECKOUT:-"$out/pr33"}
if [ -z "${PR33_CHECKOUT:-}" ]; then
    git init -q "$checkout"
    git -C "$checkout" fetch --depth=1 https://github.com/yangsichan/tilelang-asc.git "$pin"
    git -C "$checkout" checkout --detach FETCH_HEAD
fi
test "$(git -C "$checkout" rev-parse HEAD)" = "$pin"
git -C "$checkout" diff --quiet HEAD -- examples/ascend/lightning_indexer_fwd
package="$checkout/examples/ascend/lightning_indexer_fwd"
base="$project/runs/p80-develop/sources/p80_live_qresident.py"
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

{
    printf 'PR33=%s\nASCEND_RT_VISIBLE_DEVICES=%s\n' "$pin" "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    sha256sum "$base"
    if command -v bisheng >/dev/null; then bisheng --version; fi
    python -c 'import tilelang, torch, torch_npu; print(tilelang.__file__); print(torch.npu.get_device_properties(0))'
} >"$out/environment.log" 2>&1

if [ "${2:-}" = --long ]; then
    shapes=(P7)
else
    shapes=(P4 P5)
    for shape in "${shapes[@]}"; do
        python "$here/../p59/measure_prepared.py" "$base" "$shape" >"$out/$shape-public.log" 2>&1
    done
fi
for shape in "${shapes[@]}"; do
    mkdir -p "$out/$shape"
    python "$here/pr33_decode.py" "$package" "$shape" "$out/$shape" --lower >"$out/$shape/lower.log" 2>&1
    sha256sum "$out/$shape/"*.asc >"$out/$shape/asc.sha256"
    python "$here/pr33_decode.py" "$package" "$shape" "$out/$shape" >"$out/$shape/paired.log" 2>&1
    if command -v msprof >/dev/null; then
        modes=(fp8_native bf16_tile256)
        if [ "$shape" = P7 ]; then modes+=(bf16_unsharded); fi
        for mode in "${modes[@]}"; do
            msprof op --aic-metrics=Memory,PipeUtilization --kernel-name=main_kernel \
                --launch-count=1 --replay-mode=kernel --output="$out/$shape/pmu-$mode" \
                python "$here/pr33_decode.py" "$package" "$shape" "$out/$shape" --profile "$mode" \
                >"$out/$shape/$mode-pmu.log" 2>&1
        done
    fi
done
