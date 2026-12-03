# p68 验证 P3 的 K DMA 能否先发射

用户补充的仿真观察：P3 的相邻两段 AIC MTE2 之间，空白长度与一组 Cube/Fixpipe 的合并活动区间一致，Cube 与 Fixpipe 彼此有较大重叠。P5 的 AIC MTE2 连续运行并覆盖了这两条计算/搬运流水。先记录为用户观察，不从定性描述推出某个事件的因果。P5 AIC 的 MTE2 没等空，意味着这个观察窗口内 AIV 没有显著反压 AIC MTE2；AIV 是否决定整个 kernel 的尾部还需单独看结束时间。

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

- 先采同一 AIC 的 2–3 个稳态 tile，把 Q 与 K 事件分开。记录 `K[k+1] DMA 开始`、`K[k] GEMM/Fixpipe 结束`、L1 槽返还及告警。对 p64/p67/p68、P5 分别回传 MTE2 空闲区间与 MTE2 对 `CUBE ∪ FIXP` 的交集，Cube 与 Fixpipe 的重叠只计一次。启动、排空与稳态分别记录，勿将不同核或不同重放拼接。
- 先确认边界精度、满长度、相邻长度不等和原地更新不出错，再比较 P3 设备主核耗时和八例普通调用。P5 仍用 score 混合核作正对照，并单独保留 AIV 活跃结束；独立 top-k 另报。
- **只有先建立重叠，再看为何 MTE2 长。** 记录实际有效 Q/K bytes、请求次数、MTE2 活跃时长和窗口墙钟。从同构建的 L2/GM 指标区分 L2 命中与外部流量，用有效 bytes/MTE2 活跃时间报告活跃搬运吞吐，另报 bytes/总窗口。按同设备、同拷贝形状及活跃核规模的对照判断是否接近带宽上限，连续忙本身不代表带宽已饱和。

回传 `ROUND_p68.md`、`RESULT.md`、同构建 ASC 与 trace 路径、覆盖范围、工具链、设备及 P1–P8 原始样本。P3 离线入口用 `../p49/lower.py SOURCE P3 OUT.asc`。
