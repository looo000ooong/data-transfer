#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf 'Usage: bash %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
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
package="$checkout/examples/ascend/lightning_indexer_fwd"
git -C "$checkout" diff --quiet HEAD -- examples/ascend/lightning_indexer_fwd
TILELANG_CACHE_DIR=$(mktemp -d "$out/jit-cache.XXXXXX")
export TILELANG_CACHE_DIR

{
    printf 'PR33=%s\nASCEND_RT_VISIBLE_DEVICES=%s\n' "$pin" "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
    if command -v bisheng >/dev/null; then bisheng --version; fi
    python -c 'import tilelang, torch, torch_npu; print(tilelang.__file__); print(torch.npu.get_device_properties(0))'
} >"$out/environment.log" 2>&1
python "$here/probe.py" "$package" "$out" --mode lower >"$out/lower.log" 2>&1
python "$here/probe.py" "$package" "$out" >"$out/P3-paired.log" 2>&1

if command -v msprof >/dev/null; then
    for mode in fp8 bf16; do
        if grep -q "\"variant\": \"$mode\", \"sampled_precision\": \"pass\"" "$out/P3-paired.log"; then
            msprof op --aic-metrics=Memory,PipeUtilization --kernel-name=main_kernel \
                --launch-count=1 --replay-mode=kernel --output="$out/pmu-$mode" \
                python "$here/probe.py" "$package" "$out" --mode "$mode" >"$out/$mode-pmu.log" 2>&1
        fi
    done
fi
