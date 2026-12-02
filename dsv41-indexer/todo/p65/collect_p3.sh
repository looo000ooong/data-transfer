#!/usr/bin/env bash
set -eu

if [ "$#" -ne 1 ]; then
    printf 'usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

task_dir=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$task_dir/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
driver="$task_dir/../p43/profile_case.py"
base="$project/runs/p64-develop/sources/p60_long_decode_fast.py"
winner="$project/runs/p64-develop/sources/p64_pair_wave_reverse.py"

msprof op --help >"$out/msprof-op-help.txt" 2>&1
sha256sum "$base" "$winner" >"$out/sources.sha256"

collect() {
    local name=$1 kernel=$2 skip=$3 source=$4
    shift 4
    msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Memory \
        --kernel-name="$kernel" --launch-count=1 --launch-skip-before-match="$skip" \
        --replay-mode=kernel --output="$out/$name" \
        python "$driver" "$source" --case P3 --warmup 0 "$@" \
        >"$out/$name.log" 2>&1
}

status=0
collect p60 "${TILELANG_KERNEL_NAME:-main_kernel}" "${TILELANG_SKIP:-0}" "$base" || status=1
collect p64 "${TILELANG_KERNEL_NAME:-main_kernel}" "${TILELANG_SKIP:-0}" "$winner" || status=1
collect cann "${CANN_KERNEL_NAME:-LightningIndexerV2}" "${CANN_SKIP:-0}" "$winner" --cann || status=1
exit "$status"
