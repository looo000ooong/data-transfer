# p90 · P3 粗分桶与长 decode P7 诊断

## P3 主测

以已晋升的 p88 为对照。p88 两轮落后同轮 CANN 约 10–12 µs，前两次选择阶段减工作量均兑现了墙钟收益。`p90_radix7` 用两次 7 位扫描代替三次扫描，得到同一个高 14 位阈值桶。桶内仍用原始 FP32 键三轮精排，保留 p88 的直方图并列配额、原索引顺序、时变长度、FP32 score 与 Fixpipe 双槽。

WSL `f31c019d` 已通过 CPU 桶边界、ASC 双槽及两个 AIV 的两轮粗分桶检查。候选 ASC SHA256 `90529253e3514d2f6c358386ed2cec4f1d15dbdcf7032d7881522fc7955930ef`。CANN 两段 64 列 ND 暂列为编译器 probe，当前构建的 `EmitL0cToUbufCopy_` 把 `asc_set_l0c_copy_nz_para` 固定为 `(1, 0, 0)`，普通 DSL 无法生成 `ndNum=2`。等 WSL 能生成同等 FP32 M-split 双槽后再上板该项。

```bash
bash dsv41-indexer/todo/p90/run_p3.sh /tmp/p90-p3 --pmu
```

固定同一卡，两轮反序测 p88、p90、p80 与 CANN，回传原始样本、p50/p90、P3 动态长度、近分、并列和大桶精度、ASC 及哈希。`--pmu` 只采 p88、p90、CANN 各一次 `msprof op` 汇总，重点看 AIV Vec、task 和 Fixpipe。p90 胜过 p88 后走 P1–P8 晋升回归，CANN 差距继续单独记录。

## P7 快速诊断

先跑完整接口的现有 public、提前绑定和 CANN。提前绑定仍走原 score/top-k 两次提交，每次新建输出，分离入口检查与绑定开销。检查原地修改 lengths 和输出持有。再用 p81 的 PR33 固定提交，在同一张卡上对照 `bf16_tile256` 八分片和 `bf16_unsharded` 平面单提交。两者都用 BF16 输入、BF16 排名、仅返回索引，结果用于判断分片收益。两份诊断 ASC 已在 p81 使用相同 WSL 构建核对。

```bash
bash dsv41-indexer/todo/p90/run_p7.sh /tmp/p90-p7 --pr33
```

若绑定即可稳定赢 CANN，记录调用方复用输入的前提，public 仍继续评估融合。若 PR33 平面单提交有余量，先移植平面完整接口；若分片明显更快，再移植同提交局部选择及归并。两者都需恢复精确 FP32 排名和返回值、索引升序、动态长度与 padding。完整接口候选再测 P6–P8，晋升前跑 P1–P8。

沿用 `f31c019d` 和 CANN 9.2。遇到 `507035` 保留设备号与错误栈，换卡用新目录重跑。同卡配对结果不跨卡合并。P7 回传 public/bound/CANN 原始样本和 PR33 诊断日志、ASC、汇总计数。工作机无需采 PipeTimeline 或计算流水交集。
