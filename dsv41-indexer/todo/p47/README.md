# p47 验证 P1 恒等融合与 P3 向量成本

p46 的 compact_lengths 通过 P2/P3，分别省 1.15 / 2.61 µs，仍调用 BroadcastTo。原始 P3 混合核采到 472.195 µs，AIV Vec 忙时比例 65.6%，高于 AIC Fixpipe 53.8% 和 Cube 49.9%。忙时支持优先检查向量工作量。实际 score epilogue 与 top-k 各占多少，仍需同核指令或阶段证据。 [p46 结果](../../ROUND_p46.md)

## P1 先上板

`p1_identity` 从 p41/p43 已验证的 M-split score 保留 Q 搬运、GEMM 和 FP32 加权归约，固定物理 K=256，一次混合核直接写 FP32 values 与升序 indices。两个 AIV 各负责一整行，以 lengths 填 `-1/-inf`。本候选仍用 32 字节对齐的 lengths 打包，记录其辅助设备任务和整个调用的实测，不能把一个混合核的两路计成两个 launch。

```bash
cd dsv41-indexer/todo/p47
OUT=$(mktemp -d /tmp/indexer-p47.XXXXXX)
python build.py "$OUT/sources"
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" hybrid p1_identity >"$OUT/P$i.log" 2>&1
done
```

P1 控制组遵循旧入口预补齐，专用候选直接传逻辑宽度 256，两个入口使用相同输入值。检查 cl=0、1、63、64、255、256 的索引和值，初筛后收集实际设备区间与干净同轮 P50/P90。保留设备、构建和分派证据。

WSL TileLang `b1950fcb` 已对 8 行、1 block 的探针生成 `/tmp/p47-p1.asc`。Fixpipe 为 mode 1，两路 AIV 的 indices/values 目的地址相差 256 个元素，每条输出 DMA 正好 1024 字节。Linux 的 `f31c019d` 全量 lowering、数值和速度待验。

## P3 下一项诊断

使用 p46 已命中的 kernel，从 Harness 的 950 device profiling 方法选取实际工具支持的 InstrTimeline 或分阶段标记。把 epilogue 的 vld/ReLU/mul/add 与 selector 的 histogram/refinement/compaction 对应到同一构建，记录每段执行的向量宽度、有效迭代数和等待。若设备不支持对应采集，做同布局 probe 的单变量替换，分开记录其附加写回量，勿跨轮次相减。优先优化实测关键段。

P2 保留同一 UB 融合控制，P4/P5 检查独立选择任务和调用边界，P6–P8 保留长 K 分片并记录选择耗时。八例都有同轮结果后再晋升候选。
