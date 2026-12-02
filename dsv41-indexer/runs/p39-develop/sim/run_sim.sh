#!/bin/bash
# Manual simulator runs for the p39 fused score+topk candidates.
# Usage:
#   ./run_sim.sh              # B_fix and C_fix, P2, launch-count=2
#   CASE=P3 ./run_sim.sh
#   LAUNCH=1 ./run_sim.sh     # only the first launch (AIV) is captured
#   SMALL=1 ./run_sim.sh      # 64-row / 4-block reduced timeline
#   DEV=5 ./run_sim.sh
set -u
source /home/w00933195/env.sh
export PATH=/root/miniconda3/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=${DEV:-4}
PY=/home/w00933195/tileops-venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/tmp/p39_sim_manual}
CASE=${CASE:-P2}
LAUNCH=${LAUNCH:-2}
mkdir -p "$OUT"

run_one() {
    local tag=$1 src=$2; shift 2
    echo "=== $tag ($src) -> $OUT/$tag ==="
    msprof op simulator --soc-version=Ascend950PR_9589 \
        --launch-count="$LAUNCH" \
        --aic-metrics=PipeUtilization,ResourceConflictRatio \
        --output="$OUT/$tag" \
        "$PY" "$HERE/trace_one.py" "$HERE/sources/$src" --case "$CASE" \
        > "$OUT/$tag.log" 2>&1
    echo "$tag rc=$?  log=$OUT/$tag.log"
}

if [ "${SMALL:-0}" = "1" ]; then
    for tag in B_fix C_fix; do
        echo "=== $tag small -> $OUT/${tag}_small ==="
        msprof op simulator --soc-version=Ascend950PR_9589 \
            --launch-count="$LAUNCH" \
            --aic-metrics=PipeUtilization,ResourceConflictRatio \
            --output="$OUT/${tag}_small" \
            "$PY" "$HERE/trace_small.py" "$HERE/sources/$tag.py" \
            --rows 64 --blocks 4 --cl 2048 \
            > "$OUT/${tag}_small.log" 2>&1
        echo "$tag small rc=$?"
    done
    exit 0
fi

run_one B_fix B_fix.py
run_one C_fix C_fix.py

for tag in B_fix C_fix; do
    d=$(ls -d "$OUT/$tag"/OPPROF_* 2>/dev/null | tail -1)
    [ -n "$d" ] && "$PY" "$HERE/parse_trace.py" "$d" --min-span 1 > "$OUT/$tag.summary.txt" 2>&1
done
echo "summaries in $OUT/*.summary.txt"
