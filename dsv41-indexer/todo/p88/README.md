# p88 · 从最后一轮直方图取得并列配额

p87 的 P3 为 384.32/383.98 µs，比 p80 快约 3%，距同轮 CANN 仍有约 19–22 µs。补充数据表明 Cube 在活跃段接近峰值，用户仿真观察到的 Cube、Fixpipe、MTE2 忙段也已基本连续。本轮只减少选择阶段的实际工作量。 [P3 Roofline](../../runs/p87-develop/P3_ROOFLINE.md)

## 候选

`p88_hist_quota` 以 p87 为底，继续用原始 FP32 键选择阈值。最后一轮 radix 直方图已经有阈值 bin 的累计计数 `C`。`C - rank` 直接给出要保留的并列分数数量，其中 `rank` 是已补偿向量尾部的零基桶内排名。这样省掉阈值确定后、正式输出前专门数严格大于阈值的一次整行扫描。最终仍按原索引顺序输出 FP32 分数，并从较小索引开始填充并列配额。

P3 的 score、N128、FP32 Fixpipe、L0B/L0C/UB 双槽和动态长度保持 p87 口径，P3 以外由 p88 试验模块的 p80 guard 处理。本轮不接入当前正式分发。CPU 模型同时核对精确阈值和配额，覆盖大桶、近分、正负零、跨桶和向量补齐。

实卡修正版取 `min{cum | cum > rank}` 作为阈值 bin 的累计计数，避开了原先的 lane 类型冲突和配额错误。生成脚本已同步实卡源码，p88 工作机 ASC SHA256 为 `6cde696c56f220c49f7c638ee220c957c1e508983b334e4ca7a4e239a65933f7`。 [p88 回传](../../runs/p88-develop/RESULT.md)

## 工作机执行

固定一张健康的 950PR，使用 TileLang `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` 和 CANN 9.2。出现 `507035` 时保留错误栈与设备号，换卡后用新目录从头重跑。

```bash
bash dsv41-indexer/todo/p88/run.sh /tmp/p88-p3 --pmu
```

1. 先核对同构建 ASC 中仍是 FP32 Fixpipe 双槽，两个 AIV 从最后一轮直方图取配额，已移除整行计数。
2. 同卡两轮反序配对 p80、p87、p88、CANN，保留 p50/p90 与原始样本。验证独立 Torch 参考、原地更新长度、负分数、全零、FP32 近分、跨桶和大桶；额外核对第 512 名并列时的精确索引顺序。
3. `--pmu` 只对 p87、p88 和 CANN 各采一次 `msprof op` 的 `Memory,PipeUtilization` 汇总。主要看 AIV Vec、task、Fixpipe 和实际命中核。工作机无需采 PipeTimeline 或计算流水交集。

回传环境、两份 ASC 与哈希、候选源码与哈希、两轮计时、精度和 PMU 日志及 CSV。最快候选的接入与晋升验证按 [p89 八例回归](../p89/README.md) 执行，CANN 差距单独跟踪。
