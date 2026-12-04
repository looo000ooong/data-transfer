# p82 · P4 BF16 单提交融合

p81 在 P4 测到 p80 public、提前绑定、CANN 的 p50 分别为 18.07、15.32、16.48 µs。PR33 同布局诊断的 FP8 和 BF16 都约 7.1 µs，使用 BF16 排序键且只返回索引。本轮验证单提交拓扑能给当前完整接口留下多少收益。

## 候选

- `p82_decode.py` 在 public 单样本入口接管连续 BF16 P4（1 行、2048 keys、top-k 512、offset 0）。8 个 mixed block 各处理 256 keys，BF16 K 使用单 64 KiB L0B 槽，沿用 p80 score 的逐头 FP32 乘加顺序。
- 两路 AIV 各将半块 FP32 分数写入同一个 8 KiB workspace，工作区走 L2 `NORMAL_PERS`。各 AIV 写回后到达跨核同步，消费者等待后一次读回，由 block 0/AIV0 执行 p80 的有符号 FP32 radix 选择。
- 每次调用直接读取设备上的 `lengths`，返回按索引升序排列的 top-k 及 FP32 分数、`-1/-inf` padding 和新输出。其余输入走 p80。

## WSL 预验证

TileLang `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` dev build。初版直线 DSL 生成了等待先于部分写回的 ASC，已将 score 放入单 tile 生产循环，选择放入独立的 AIV 循环。最终 WSL ASC SHA256 `d6fbe0c0dd3ad2b0b4761933acf6f28d8af2b00bd300938e99f407522998bcba`。已核对单槽、两路 512 B 回写、MTE3 flag 8 到达 / MTE2 flag 8 等待，以及之后的 8192 B FP32 读回。工作机 ASC 为最终依据，`audit_asc.py` 在上板前检查上述交接指令顺序。

WSL 的 CANN 8.5 Bisheng 拒绝 `dav-3510`，本地验证完成到 ASC。950 设备二进制由工作机 CANN 9.2 编译。

## 工作机执行

在 data-transfer 根目录，从同一 TileLang 提交的 dev build 运行。先跑两轮 P4，第二轮反转交错计时起始顺序。

```bash
bash dsv41-indexer/todo/p82/run.sh /tmp/p82-p4
```

精度检查包含独立 Torch 参考、原地更新长度 0/1/63/64/65/511/512/513/2047/2048、有符号分数、全等分数、舍入后会碰撞的 FP32 近分和输出持有。每轮测 `p80_public`、`p80_prepared`、`p82_fused`、`cann` 的完整调用并保留原始样本。若两轮 P4 的 p50/p90 均优于 CANN 且精度通过，再跑晋升所需八例回归。

```bash
bash dsv41-indexer/todo/p82/run.sh /tmp/p82-full --full
```

回传 `environment.log`、`P4.asc`、`asc.sha256`、`P4-lower.log`、`P4-asc-audit.log`、`P4-a.log`、`P4-b.log` 和已执行的全量回归日志。若 ASC 检查失败，返回生成代码和失败日志，暂停设备运行。若精度失败，回传失败用例和错误栈。若两轮有性能分歧，优先复测；需要归因时仅补 `msprof op` 的任务耗时和汇总计数。工作机无需采 PipeTimeline 或计算流水交集。P5 迁移依据 P4 回传另行决定。
