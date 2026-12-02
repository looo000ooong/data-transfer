# p60 RESULT

## 结论

- `p60_long_decode_fast` P1–P8 精度全过；P6–P8 的 lengths 原地更新、
  旧输出保留、非连续 K 回退全过。
- 长 decode 提速：P6 22.62 → 19.31（−14.6%）、P7 22.44 → 19.25（−14.2%）、
  P8 22.36 → 19.39 µs（−13.3%）；同轮比值 1.009 / 1.034 / 1.031，均 ≥0.9×。
- 设备段不变：P6 score 6.09/6.07 + topk 10.63、busy 16.72；CANN 16.29 µs。
- P6 span 87.74 → 32.42 µs，收益主要来自提交间隔。
- P1–P5 回归正常；P4/P5 保留 p59 显式绑定。

## 当前最优算子

- 版本：`p60_long_decode_fast`（P6–P8 快速分派；P4/P5 可用 p59 显式绑定）
- 位置：`runs/p60-develop/sources/p60_long_decode_fast.py`
- 性能比（CANN/ours，p60 同轮）：P1 1.205、P2 0.937、P3 0.898、
  P4 0.913、P5 1.264、P6 1.009、P7 1.034、P8 1.031。

## 计时（µs，同轮 validate）

| case | p59_prepared | p60_long_decode_fast |
|---|---|---|
| P4 | 19.81 | 20.10 |
| P5 | 18.93 | 19.00 |
| P6 | 22.62 | 19.31 |
| P7 | 22.44 | 19.25 |
| P8 | 22.36 | 19.39 |

## 证据

- `raw/`：P1–P8 日志、P3 复测、lengths 校验、P6 三份 trace 日志
- `sources/`：p59_prepared.py、p60_long_decode_fast.py
