# p63 RESULT

## 结论

- 两个候选 P1–P8 精度全过；P2/P3 initial、in_place_update 全过；
  near-ties（n=2048/32768）三版全过。
- 两个候选都回退：
  - `p63_no_hi_store`：P3 440.29 → 456.46 µs（+3.67%，三轮）；
    P2 230.51 → 237.88（+3.20%，三轮）。
  - `p63_refine_mul_scale`：P3 440.14 → 452.82 µs（+2.88%，三轮）；
    P2 231.21 → 238.65（+3.22%，两轮）。
- P3 trace：主核 434.38/434.41 → 451.39/451.42（no_hi）、447.06/447.09（mul）；
  AIC cycles 19.27M → 20.15M / 19.94M。
- ASC 确认改写生效：no_hi 不再生成上界 UB store；mul 为 `vmuls(iv,127)`。
- P6–P8 的 mul 候选无稳定收益（三轮在噪声内偏慢）。
- **两个候选都不晋升，保留 `p60_long_decode_fast` 为当前最优。**

## 当前最优算子

- 版本：`p60_long_decode_fast`（P6–P8 快速分派；P4/P5 可用 p59 显式绑定）
- 位置：`runs/p60-develop/sources/p60_long_decode_fast.py`
- p60 对照本轮 P3 约 0.899–0.901×（CANN 394.8–396.8 / 439.6–441.3）。

## 计时（µs，同轮 validate）

| case | p60 | p63_no_hi_store | p63_refine_mul_scale |
|---|---|---|---|
| P1 | 14.72 | 14.55 | 14.64 |
| P2 | 230.51 | 237.88 | 238.65 |
| P3 | 440.29 | 456.46 | 452.82 |
| P4 | 19.64 | 19.70 | 20.08 |
| P5 | 18.47 | 18.62 | 18.51 |
| P6 | 19.23 | — | 19.34 |
| P7 | 19.22 | — | 19.28 |
| P8 | 19.20 | — | 19.22 |

## 证据

- `raw/`：P1–P8 日志与复测、P2/P3 edge、near-ties、三份 P3 ASC、
  lowering 日志、四份 P3 trace 日志与解析结果
- `sources/`：p60_long_decode_fast.py、p63_no_hi_store.py、p63_refine_mul_scale.py
