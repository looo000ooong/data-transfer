# p54 RESULT

## 结论

- 两候选 P1–P8 与 P2/P3 边界精度全过。
- `p54_epilogue_unroll4` 回退：P2 +16.2%、P3 +16.8%。
- `p54_epilogue_two_chains` 中性：P2 +0.10%、P3 +0.29%。
- P3 PipeTimeline：441.38 µs / 28 blocks / 56 mix；AIC cube 0.532、
  Fixpipe 0.561；AIV vec 0.682；AIC/AIV 活跃 426.2/429.9 µs，几乎完全重叠。
- `Source,PCSampling` 本轮为空（无 kernel 数据），阶段归因用 PipeTimeline。
- **保留 `p50_hist_register` 为当前最优。**

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p54 同轮）：P1 1.18、P2 0.941、P3 0.900、P4 1.05、
  P5 0.807、P6 0.914、P7 0.886、P8 0.918。

## 计时（µs，同轮对照）

| case | p50_hist_register | unroll4 | two_chains |
|---|---|---|---|
| P1 | 14.46 | 14.67 | 14.60 |
| P2 | 231.15 | 268.67 | 231.30 |
| P3 | 440.46 | 514.51 | 442.06 |
| P6 | 22.18 | 22.22 | 21.60 |
| P7 | 21.86 | 21.90 | 21.88 |
| P8 | 21.78 | 21.89 | 22.06 |

## 证据

- `raw/`：P1–P8 日志、P2/P3 边界、三份 ASC、P3 PipeUtilization/OpBasicInfo
- `sources/`：3 个变体源码
