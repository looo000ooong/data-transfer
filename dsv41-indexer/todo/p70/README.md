# p70 验证 P3 小 tile、CV 缓冲与 P2 迁移

p69 的 P3 最优版是 `p69_n256`，实卡比 p64 快 2.4%–2.5%。仿真中部分计算区间已有 MTE2 与 Cube/Fixpipe 重叠，其他区间仍有空泡。显式 L0 版实卡回退约 9.8%。本轮从 `p69_n256` 出发，分开测试 tile 粒度和编译器排程。

| 候选 | 改动 | 主要关注 |
|---|---|---|
| `p70_p3_n128` | 仅 P3 的 K tile 从 256 缩到 128 | 单次 K DMA 从 64 KiB 降至 32 KiB，满长度的 tile 从 8 增到 16。单个 GEMM 的归约从 2 条短 MMAD 变成 1 条完整 MMAD。观察额外 DMA/Fixpipe 交接是否抵消收益。 |
| `p70_p3_stage3` | 仅 P3 在 N=256 下把 `T.Pipelined` 从 2 调为 3 | 生成代码仍是两个 K L1 槽。检查变化落到哪些 CV 缓冲和同步上，再验证延迟。 |
| `p70_p2_n256` | 仅 P2 把 p69 已实测的 N=256 迁移过去 | P2 与 P3 的长度分布和任务映射不同，独立测收益。 |

P1 继续作为回归用例。它的组内只有一个 K tile，后续需单独设计跨组预取。P4–P8 同轮回归。

## WSL 生成代码

用 TileLang `b1950fcb` 生成了三版候选和 P3 对照的 ASC。N128 确认为 16 步、两个 K L1 槽，GEMM 模板的归约子块宽为 128。P2 N256 确认为 8 步、两个 K L1 槽。P3 stage3 保留两个 K L1 槽和每 tile 两次 GEMM；对照的两个 Fixpipe 输出各写一个固定 UB 槽，stage3 给其中一个输出增加了按 tile 奇偶交替的第二个 UB 槽，并把对应的 CV 事件编号改成按槽轮换。以工作机构建的 ASC 复核这些关系，再解释板测数据。

## 工作机实测

```bash
cd dsv41-indexer/todo/p70
OUT=$(mktemp -d /tmp/indexer-p70.XXXXXX)
python build.py "$OUT/sources" || exit

variants=(p69_n256)
for item in P3/p70_p3_n128 P3/p70_p3_stage3 P2/p70_p2_n256; do
    case_id=${item%/*}
    name=${item#*/}
    if python ../p49/edge.py "$OUT/sources/$name.py" "$case_id" \
        --extra-edges 127 128 129 255 256 257 >"$OUT/$name-edge.log" 2>&1; then
        variants+=("$name")
    fi
done

for case_id in P3 P2 P1 P4 P5 P6 P7 P8 P3 P2; do
    run=$(mktemp -d "$OUT/$case_id.XXXXXX")
    python ../p40/validate.py "$OUT/sources" "$case_id" "${variants[@]}" >"$run/validate.log" 2>&1
done
```

边界用例检查可见长度、相邻长度不等和原地更新。回传失败日志、P1–P8 的同轮精度和 p50/p90、CANN baseline、P2/P3 原始样本及设备/工具链。如有候选异常退出，记录构建和用例后，用通过的候选补齐八例。工作机跳过 PipeTimeline、交集统计和带宽采集。

可用 `../p49/lower.py SOURCE P3 OUT.asc --blk-n 128` 生成 N128 版 ASC，stage3 改为 256。P2 迁移版用 `SOURCE P2 OUT.asc --blk-n 256`。

## 如何决定下一轮

- N128 若能稳定改善 p50/p90，优先保留并复核 P3 的空泡是否整体缩短。若回退，保留 N256 并转向 CV 交接。
- stage3 若表现更好，按 ASC 比较 Fixpipe 与 AIV 缓冲复用和相应事件，确认实际改变后再扩展到 P2。若几轮持平，不继续扫 stage 数。
- P2 的 N256 单独晋升，以 P2 边界和 p50/p90 为准。
- 仿真只用于复核实卡有收益的 P3 候选。固定同一个 AIC，用文字描述 MTE2 与 Cube/Fixpipe 重叠的区段以及空泡是否整体变化。已有 p69 仿真够作起点。
