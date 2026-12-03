# p73 用可见长度驱动 score 流水

当前最优仍是 p71 的 `p70_p2_n256_stage3`。p72 在设备 4 测得 P3 AIC GM→L1 为 640.13 MiB，和当前 tile 方案的 Q/K 静态 payload 相差约 0.02%。MTE2 中位忙时 202.06 µs，占每核约 49.1%，活跃带宽 119.2 GB/s。同设备 `copy-hot` 的忙时占比为 97.1%、活跃带宽 101.3 GB/s。优先验证发射和交接。现有 PMU 支持定位方向，参考核的负载和缓存行为不同，尚未测到硬件峰值。

P2 的占比 47.7%、活跃带宽 121.6 GB/s，因此本轮同时覆盖 P2。P1 的专用核组内只有一个 K tile，继续保留原始输入和八例回归。P5 score 复用 p72 的正对照。

## 候选

- `p73_visible_loop` 在每个四行组开头计算一次最大可见长度。score 循环只执行 `min(nt, ceil(max(0, group_max) / 256))` 步，去掉逐 K tile 的长度比较与分支，保留 N256、两路 GEMM/Fixpipe 和各自的 stage 数。p61 曾提升长度读取，仍保留了固定上界与内层分支。
- `p73_visible_offset` 在相同动态循环上启用 `enable_offset`，给编译器机会将下一 tile K 的 GM→L1 与当前 tile 的消费放到相邻迭代。p67/p68 曾尝试预取并回退，本轮以去除逐 tile 分支为差别。以同构建 ASC 验证是否有实际偏移和对应的事件。

两个候选保留当前搬运字节、top-k 语义、行级 mask 和波次分派。精度覆盖全零组、只有最后一行有效、255/256/257、511/512/513、2047/2048 和原地更新，再看延迟。

WSL 已生成两版的 P2 和 P3 ASC。`visible_loop` 的 score 上界随组变化，循环内仍有编译器生成的地址边界保护。`visible_offset` 的 AIC 循环扩为 `visible_tiles + 2`，在同一个排程步里，先发 K[t] 的 DMA，再执行一路 K[t−1] 的 GEMM，另一路仍用 K[t]。这已改变源码对应 tile 的发射顺序。offset 的 lowering 对若干缓冲报了非仿射版本计算告警，先核对工作机 ASC 与变长组边界精度，实际重叠和时延由仿真与板测确认。

## 工作机步骤

```bash
cd dsv41-indexer/todo/p73
OUT=$(mktemp -d /tmp/indexer-p73.XXXXXX)
python build.py "$OUT/sources" || exit
base=p70_p2_n256_stage3
variants=("$base")
for name in p73_visible_loop p73_visible_offset; do
    if python ../p49/edge.py "$OUT/sources/$name.py" P3 \
        --extra-edges 0 0 0 0 0 0 0 1 255 256 257 511 512 513 2047 2048 \
        >"$OUT/$name-P3-edge.log" 2>&1 &&
       python ../p49/edge.py "$OUT/sources/$name.py" P2 \
        --extra-edges 0 0 0 0 0 0 0 1 255 256 257 511 512 513 2047 2048 \
        >"$OUT/$name-P2-edge.log" 2>&1; then
        variants+=("$name")
    fi
done
for case_id in P3 P2 P1 P4 P5 P6 P7 P8 P3 P2; do
    run=$(mktemp -d "$OUT/$case_id.XXXXXX")
    python ../p40/validate.py "$OUT/sources" "$case_id" "${variants[@]}" >"$run/validate.log" 2>&1
done
```

保留所有失败日志。边界通过后先看 P3/P2 同轮 p50/p90，再看八例回归。工作机用 `../p49/lower.py SOURCE P3 OUT.asc --blk-n 256` 核对实际 K 循环上界、GM→L1 发射与等待、GEMM/Fixpipe 的相对顺序以及 lowering 告警，P2 同理。若 P3 有稳定收益，用以下命令在同一设备采一组轻量 PMU 对照。工作机继续跳过 PipeTimeline 和流水交集统计。

```bash
# 设为实际胜出的候选名
winner=p73_visible_offset
INDEXER_SOURCE="$OUT/sources/$base.py" bash ../p72/collect.sh "$OUT/pmu-base" P3
INDEXER_SOURCE="$OUT/sources/$winner.py" bash ../p72/collect.sh "$OUT/pmu-winner" P3
```

回传八例精度、配对 p50/p90、P2/P3 边界、候选 ASC 和工具链。PMU 关注 GM→L1 流量与绝对忙时、task duration、活跃与任务带宽，避免仅按忙时占比选版。用户只在出现有收益的版本后用同一个 AIC 看 pipe 忙闲，观察相同区段的空泡是否缩短。
