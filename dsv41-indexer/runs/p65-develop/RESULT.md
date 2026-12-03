# p65 RESULT

## 结论

- 本轮为诊断轮，无新算子；p64 仍为当前最优。
- p64 的 −1.25% 来自尾部均衡：AIC 每块 max 437.68→435.23、median 427.90→423.67；
  AIV max 441.26→438.80、median 431.53→427.31。
- 各 pipe 中位数基本不变（cube 228→223、fixpipe 242→237、vec 293→289），
  说明不是 K 复用或流水缩短。
- 与 CANN 的差距不在尾部：CANN AIC 块间跨度约 107 µs，我们只有约 25 µs；
  差距在每块 pipe 工作量，主要是 AIC fixpipe（约 2× CANN）和 AIV vec（+32%）。
- 八例回归正常：P3 440.68→435.17（−1.25%，比值 0.910）、第二轮 439.41→434.06
  （0.910）；其余在噪声内。

## 当前最优算子

- 版本：`p64_pair_wave_reverse`
- 位置：`runs/p64-develop/sources/p64_pair_wave_reverse.py`
- 说明：仅 P3（B=4、S=2048）融合核使用奇偶波往返任务分配；其他 shape 与 p60 一致。

## P3 每块 pipe 中位数（µs）

| 版本 | AIC total med | AIC cube | AIC fixpipe | AIV vec | AIV scalar | AIV mte3 |
|---|---|---|---|---|---|---|
| p60 | 427.90 | 228.38 | 241.54 | 293.01 | 44.24 | 32.38 |
| p64 | 423.67 | 223.42 | 237.13 | 288.91 | 44.19 | 32.59 |
| CANN | 328.42 | 192.70 | 120.46 | 219.12 | 90.31 | 82.17 |

## 采集限制

- p60 设备 4 全量指标；p64 设备 4 仅 PipeTimeline（组合指标两次 507035）；
  CANN 设备 5（默认精确核名未命中，用 `*LightningIndexer*`）。
- p60/p64 同设备可比；CANN 跨设备只作量级与结构参考。

## 证据

- `raw/`：八例日志、P3 两轮、三份 `OpBasicInfo`/`PipeUtilization` 等 CSV、
  采集日志、`sources.sha256`、`msprof-op-help.txt`
