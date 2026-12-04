# p83 · P5 单提交融合，复测 P3/P4

p82 晋升了 P4 public。专测两轮 p50 为 14.87/14.91 µs，p80 public 为 19.98/20.08 µs，CANN 为 16.56/17.04 µs。八例精度通过。全量回归里还有一轮 P4 CANN 12.43 µs、p82 15.07 µs，反序轮 CANN 回到 17.10 µs。P3 的同轮 p82/CANN 为 396.37/364.25 µs，P5 为 18.31/16.83 µs。P3/P4 都需要用同卡配对样本确认。

## P5 候选

- 把 P4 验证过的单提交拓扑迁到 16 行 P5。参考 PR33 的分工，把 128 个 N256 tile 连续分给 28 个 mixed block，每块 4–5 tile，Q 在同一行的 tile 间驻 L0A。BF16 K 只有一个 64 KiB L0B 槽，L1 使用两个槽。
- 两个 AIV 各写半 tile 到 128 KiB FP32 工作区，全体在 MTE3 写回后到达旗标，MTE2 等待后由 16 个 AIV 各读一行并做精确 FP32 top-k。沿用 p82 的 FP32 逐头累加和 radix 选择，读取每行的实时长度，输出升序索引、FP32 值和 `-1/-inf` padding。
- 入口仅接管连续 P5 BF16、offset 0、top-k 512。其余形状直接委托已晋升的 p82/p80。

## WSL 预验证

使用 `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` dev build。P5 ASC SHA256 为 `6b7eed7e1e569281192d7b54d1f53a34d5dee48c43baa1ebb3a800153c6a99b1`。已检查 64 KiB L0B 单槽，写回、全体到达、等待、读回的顺序，以及两路消费者的 FP32 读回。lowering 输出有非仿射多缓冲告警，工作机保留完整日志。950 设备编译由工作机 CANN 9.2 完成。

## 工作机

从 `data-transfer` 根目录执行，P5、P3、P4 使用同一张健康卡和同一套 TileLang/CANN 构建。每例各跑两轮交错计时并反转起始顺序。若遇 `507035`，先保留错误日志；换卡后从该次命令开头重跑，避免跨卡合并结果。

```bash
bash dsv41-indexer/todo/p83/run.sh /tmp/p83-check
```

1. **P5 主测。** 先生成并检查工作机 ASC，再测 `p82_public`、`p83_public`、`p80_prepared`、`cann`。验证独立参考、16 行不同长度及原地反转、负分数、全等分数、BF16 舍入碰撞、跨 batch 行隔离和输出持有。两轮精度通过且 public 的 p50/p90 均低于 p82 和 CANN，才进入八例晋升回归。
2. **P3/P4 复测。** P3 若两轮仍接近 396 vs 364 µs，下一轮优先追 P3 的差距。P4 保留 p82/public、p80 public/prepared 及 CANN，核对 12.43 µs 能否重现。对不同设备或明显分离的样本分别报告。
3. **八例回归。** P5 达到晋升条件后，原卡运行下面命令。已有的 P3/P4/P5 两轮会重跑，另外补齐 P1/P2/P6/P7/P8。

```bash
bash dsv41-indexer/todo/p83/run.sh /tmp/p83-full --full
```

回传环境、P5 ASC/哈希/lowering 日志、各轮 p50/p90 和原始样本、精度日志，有报错时附错误栈。P5 正确但速度不足时，按需补一组 `msprof op` 的 task duration、MTE2、Fixpipe 和 GM→L1 汇总。工作机无需采 PipeTimeline 或统计流水交集。
