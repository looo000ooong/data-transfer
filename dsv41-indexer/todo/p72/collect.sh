#!/usr/bin/env bash
set -eu

if [ "$#" -lt 1 ]; then
    printf 'usage: %s OUTPUT_DIR [P1 P2 P3 P4 P5 P6 P7 P8 copy-hot copy-stream cann-P3]\n' "$0" >&2
    exit 2
fi

task_dir=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$task_dir/../.." && pwd)
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
shift
if [ "$#" -eq 0 ]; then
    set -- P3 P1 P2 P5 copy-hot
fi
source_file=$(realpath -- "${INDEXER_SOURCE:-$project/runs/p71-develop/sources/p70_p2_n256_stage3.py}")
driver="$task_dir/../p43/profile_case.py"
metrics=${MTE2_METRICS:-Memory,PipeUtilization,L2Cache}
msprof op --help >"$out/msprof-op-help.txt" 2>&1
sha256sum "$source_file" "$task_dir/copy_ref.py" >"$out/sources.sha256"

collect() {
    local label=$1 kernel=$2
    shift 2
    local run
    run=$(mktemp -d "$out/$label.XXXXXX") || return
    if ! msprof op --aic-metrics="$metrics" --kernel-name="$kernel" --launch-count=1 \
        --launch-skip-before-match=0 --replay-mode=kernel --output="$run" \
        python "$@" >"$run/msprof.log" 2>&1; then
        printf 'collection failed: %s\n' "$run" >&2
        return 1
    fi
    local -a exports
    mapfile -t exports < <(find "$run" -name OpBasicInfo.csv -type f)
    if [ "${#exports[@]}" -ne 1 ]; then
        printf 'expected one OpBasicInfo.csv: %s\n' "$run" >&2
        return 1
    fi
    python "$task_dir/summarize.py" "$(dirname -- "${exports[0]}")" >"$run/mte2.json"
}

status=0
for target in "$@"; do
    case $target in
        P[1-8])
            collect "$target" "${TILELANG_KERNEL_NAME:-main_kernel}" \
                "$driver" "$source_file" --case "$target" --warmup 0 --logical-p1 || status=1
            ;;
        copy-hot)
            collect "$target" "${COPY_KERNEL_NAME:-main_kernel}" "$task_dir/copy_ref.py" || status=1
            ;;
        copy-stream)
            collect "$target" "${COPY_KERNEL_NAME:-main_kernel}" "$task_dir/copy_ref.py" --streaming || status=1
            ;;
        cann-P3)
            collect "$target" "${CANN_KERNEL_NAME:-*LightningIndexer*}" \
                "$driver" "$source_file" --case P3 --warmup 0 --cann || status=1
            ;;
        *)
            printf 'unknown target: %s\n' "$target" >&2
            status=2
            ;;
    esac
done
exit "$status"
