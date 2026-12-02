# p61 RESULT

## 结论

- `p61_group_max` P1–P8 精度全过；P2/P3 的 initial、in_place_update 全过。
- 无收益：P3 439.85 → 442.02 µs（+0.49%），P2 230.65 → 231.19（+0.23%）；
  其余差异在噪声内。
- P3 设备主核 AIC/AIV 435.32 → 437.33 µs，AIC cycles +0.49%，AIV cycles +0.49%；
  守卫提升未减少活跃区间或等待。
- **不晋升 p61，保留 `p60_long_decode_fast` 为当前最优。**

## 当前最优算子

- 版本：`p60_long_decode_fast`（P6–P8 快速分派；P4/P5 可用 p59 显式绑定）
- 位置：`runs/p60-develop/sources/p60_long_decode_fast.py`
- 性能比（CANN/ours，p61 同轮配对）：P1 1.342、P2 0.942、P3 0.894、
  P4 0.951、P5 1.027、P6 1.041、P7 1.267、P8 0.976。

## 计时（µs，同轮 validate）

| case | p60_long_decode_fast | p61_group_max |
|---|---|---|
| P1 | 14.68 | 14.66 |
| P2 | 230.65 | 231.19 |
| P3 | 439.85 | 442.02 |
| P4 | 20.10 | 20.08 |
| P5 | 19.18 | 19.30 |
| P6 | 19.16 | 19.41 |
| P7 | 20.57 | 20.15 |
| P8 | 19.31 | 19.38 |

## 证据

- `raw/`：P1–P8 日志、P3 复测、P2/P3 edge 日志、两份 P3 ASC、
  两份 lowering 日志、两份 P3 trace 日志
- `sources/`：p60_long_decode_fast.py、p61_group_max.py
