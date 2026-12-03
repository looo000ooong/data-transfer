# p69 用 P3 验证 K 的 L1 槽早返

p68 八例精度通过，P3 同轮 p50 从 435.38 µs 退到 478.05 µs。用户在仿真里确认，下一块 K 的 MTE2 仍等上一块 Cube 和 Fixpipe 都结束，空泡基本没变。p68 的 ASC 虽把 DMA 写到两次 GEMM 之间，DMA 前仍有 MTE2 barrier 和 L1 返槽等待，lowering 还报跨迭代事件环 malformed。本轮继续以 p64 为对照，先处理 P3。P2 共用融合路径，P1 组内只有一个 K tile，后续需单独验证组间预取。

## 本轮候选

| 构建 | P3 变化 | 验证目的 |
|---|---|---|
| `p64_pair_wave_reverse` | K tile 512，GEMM 从 L1 读操作数 | 同轮对照 |
| `p69_n256` | K tile 256，保留原 GEMM 入口 | 测 tile 粒度、槽大小和循环开销 |
| `p69_n256_l0` | K tile 256，显式搬一次 K L1→L0B 供同 tile 的两次 MMAD 共用，Q 分别搬到 L0A | 测能否在 Cube/Fixpipe 结束前释放 K 的 L1 槽并发出下一块 DMA |

候选只改 P3 分发。满长度时 tile 数从 4 增至 8，单块 bf16 K 从 128 KiB 降到 64 KiB，总 K 数据量相同。更多循环和 Fixpipe 交接可能抵消掩盖收益，需保留普通延迟的配对对照。AIV epilogue 随 tile 宽度分片，top-k 路径沿用 p64。

## 离线生成代码

WSL 已生成两个 P3 候选的 ASC，位于容器 `/tmp/indexer-p69/`。P5 正对照的 K 搬入 L0B 后、MMAD 前发出 `MTE1→MTE2` 返槽通知。P3 的 `p69_n256` 仍在两次 L1 GEMM 调用之后通知返槽。P3 的 `p69_n256_l0` 已生成两块 K L1 槽，每槽 32768 个 bf16，并在 `asc_copy_l12l0b` 后、首条 `asc_mmad` 前通知返槽。

显式版的 L0B 仍是单槽，下一次 L1→L0B 前有上一 tile 第二条 MMAD 完成的 `M→MTE1` 等待。这个依赖与 GM→L1 的返槽事件分开。两版的下一条 K DMA 在生成代码中仍位于循环的下一步，是否实际覆盖上一块 Cube/Fixpipe 要看仿真。

## 工作机怎么跑

```bash
cd dsv41-indexer/todo/p69
set -e
OUT=$(mktemp -d /tmp/indexer-p69.XXXXXX)
python build.py "$OUT/sources"
variants=(p64_pair_wave_reverse p69_n256 p69_n256_l0)
for name in "${variants[@]}"; do
    python ../p49/edge.py "$OUT/sources/$name.py" P3 >"$OUT/$name-edge.log" 2>&1
done
for i in 3 1 2 4 5 6 7 8 3; do
    run=$(mktemp -d "$OUT/P$i.XXXXXX")
    python ../p40/validate.py "$OUT/sources" "P$i" "${variants[@]}" >"$run/validate.log" 2>&1
done
```

回传候选精度、P1–P8 的同轮 p50/p90 和 CANN baseline、P3 两轮原始日志、设备/工具链及 P3 ASC。边界检查覆盖满长度、相邻长度不等和原地更新。若某个候选边界失败，先记录失败，并用通过的候选跑完八例。生成 ASC 可以复用下列入口，p64 省略 `--blk-n 256`。工作机只做精度、普通计时和 ASC 核对，跳过 PipeTimeline、交集统计和带宽采集。

```bash
python ../p49/lower.py "$OUT/sources/p69_n256_l0.py" P3 "$OUT/p69_n256_l0-P3.asc" --blk-n 256
```

## 用户仿真观察

先选 P3 显式 L0 版里同一个 AIC、同一组内连续可见的中间 K tile，避开开头填流水和结尾排空。只需文字反馈，下一块 **K** 的 GM→L1 是否早于上一块 Cube/Fixpipe 的结束，原先的完整空泡是否变短或移到其他等待。若有变化，再用同一口径看 `p69_n256`，确认变化来自 tile 粒度还是显式早返。若仍完全串行且能直接看见是哪个等待挡住下一块 K DMA，可以顺手带一句。P5 复用已有仿真观察。

若显式版有重叠但延迟回退，保留早返为有效机制，下一轮检查 256 宽带来的额外交接开销。若两版均无重叠，继续追查下一步 K DMA 前的事件与发射限制。P3 验证有效后再迁移 P2，并针对 P1 检查跨组预取。带宽分析等掩盖问题定位后再做。

## 回传后的 P3 仿真对齐

用户进一步观察到三段节奏。起初两个 Cube/Fixpipe 块各有空泡，中段常见两块一组、后一块有空泡，后段有四块连续与 MTE2 重叠。两版 ASC 都给每个有效 K tile 发出一条 K GM→L1、两条 GEMM 和两次 Fixpipe。这个关系用来对齐指令。若按底层 MMAD 数，`p69_n256` 的 L1 GEMM 每次有两个 K=64 的 MMAD，显式版每次只有一个 K=128 的 MMAD。仿真框的个数取决于显示粒度。

标准 P3 输入的可见 K 长度随 query 行递增，一个四行组实际只计算可见的 1–8 个 K tile。ASC 每次进入新组先搬两块 Q，组尾还有同步。组内 Fixpipe 写回 UB 前也要等 AIV 返还对应槽位，等待可以经 L0C 复用传给 Cube。这些是可核对的节奏变化来源，现有描述不足以把三段逐一对应到这些依赖。

优先看当前最优 `p69_n256` 的四块连续重叠区间，固定同一个 AIC。只需确认其中一条重叠的 MTE2 是否是同组的下一条 K GM→L1。若能看 GM 源地址，同组相邻 K DMA 前进 32768 个 bf16（64 KiB）；若能看 L1 目的地址，两条 K 槽交替，组首 Q 搬到另外两处。若确认同组下一条 K DMA 在上一 tile 的最后一次 Fixpipe 结束前启动，则已出现局部跨 tile 重叠。用户只需反馈这一点。后续优先对比同一组中偶发空泡的位置，再决定检查 L1 返槽还是 Fixpipe/AIV 的同步。

工作机回传的 ASC 中，`p69_n256` 是两个 K L1 槽，返槽通知在两条 GEMM 调用后。显式版是单 K L1 槽，返槽在第一条 MMAD 前，K L0B 也是单槽。此前 WSL 的显式 ASC 生成了双 K L1 槽，所以核对仿真中的槽数须对照仿真所用版本。板测中 `p69_n256` P3 约 0.94× CANN 并晋升，显式版回退约 9.8%。两版显示相同的空泡节奏，单凭这一点无法把改善归到显式早返。
