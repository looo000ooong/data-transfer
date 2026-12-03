# p68 验证 P3 的 K DMA 能否先发射

用户在 P1–P3 仿真均看到了 MTE2 掩盖不足，先以 P3 定位。有相邻两段 AIC MTE2 之间的空白，长度与一组 Cube/Fixpipe 的合并活动区间一致，Cube 与 Fixpipe 彼此有较大重叠。P5 的 AIC MTE2 连续运行并覆盖这两条流水。P1 专用路径组内只有一个 K tile，后续需单独检查组间预取。P2 与 P3 共用融合路径，本轮同时做精度和性能回归。

p67 两版的精度全过，但 P3 的 K offset 回退约 15.7%，AIV lengths 前移回退约 6.4%，继续用 p64。工作机 ASC 确认 offset 的 L1 地址分开，但在同一流水步的生成代码里，先出现旧 tile 的 GEMM/Fixpipe 和相关等待，再出现下一条 K DMA 的发射。p67 没回传逐 pipe 交集，所以不能从这个顺序或性能回退判定实际重叠为零。

`p68_producer_first` 以 p67 的两个物理 L1 槽为基础，改用显式五步循环。步 0 先填充，步 1–3 在源代码中先发新 K 再消费旧 K，步 4 只排空。每次 DMA 按当前逻辑 K 的可见性检验，计算按上一逻辑 K 检验。AIV 保留 p64 的 lengths 搬运，隔离 AIC 变化。

WSL `wyl` 经 `/workspace/use_tilelang_main.sh` 在 TileLang `b1950fcb` 生成了 P3 ASC，位于 `/tmp/indexer-p68/p68-P3.asc`。实际发射顺序比 p67 提前，但新 K DMA 仍位于旧 K 的两次 GEMM 之间，且前面还有 MTE2 流水屏障和 MTE1 槽返还等待。L1 两槽物理间隔仍为 65536 bf16。生成代码只支持验证部分前移与地址，实际 MTE2 和 Fixpipe 的重叠、设备精度和延迟要靠同次仿真或实卡。

```bash
cd dsv41-indexer/todo/p68
OUT=$(mktemp -d /tmp/indexer-p68.XXXXXX)
python build.py "$OUT/sources"
for case in P2 P3; do
    python ../p49/edge.py "$OUT/sources/p68_producer_first.py" "$case" \
        >"$OUT/$case-edge.log" 2>&1
done
for i in 3 2 1 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p64_pair_wave_reverse p68_producer_first \
        >"$OUT/P$i.log" 2>&1
done
```

- **工作机只做精度、普通计时与生成代码核对。** P3 优先测两轮配对，并比较八例的普通调用 p50/p90。保留 P2/P3 的满长度、相邻长度不等和原地更新检查。若已有设备主核计时可顺手附上。无需为本轮单独启动 PipeTimeline、计算交集或采集带宽指标。
- **流水由用户在仿真中观察并反馈。** 先看 P3 的相邻两次 K DMA 之间，是否还隔着完整的上一块 Cube/Fixpipe 区间，以及空泡是否缩短、是否移到别的等待。能稳定重叠后再讨论 MTE2 持续时间和带宽。P5 用已有仿真观察作正对照。

回传 `ROUND_p68.md`、`RESULT.md`、同构建 ASC、工具链、设备及 P1–P8 原始样本。P3 离线入口用 `../p49/lower.py SOURCE P3 OUT.asc`。
