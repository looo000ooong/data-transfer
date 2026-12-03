# p67 RESULT

## 结论

- 两候选 P1–P8 精度全过；P2/P3 initial、in_place_update 全过。
- 两候选都回退：
  - `p67_k_offset`：P3 434.43→502.74（+15.7%），复测 434.37→503.55；
    P2 230.90→268.65（+16.4%）。
  - `p67_lengths_prefetch`：P3 434.69→462.61（+6.4%），复测 434.62→462.49；
    P2 230.70→242.66（+5.2%）。
- P3 trace：主核 427.26/427.28 → 496.82/496.85（k_offset）、
  457.08/457.11（lengths）；AIC cycles 19.19M → 22.00M / 20.42M。
- ASC：k_offset 已生成 `kt&1` 槽与 `(kt+1)&1` 消费；lengths 两条 256B 搬运
  已前移，但 ASC 从 34.8KB 涨到 53.2KB（+53%）。
- **两候选都不晋升，保留 `p64_pair_wave_reverse`。**

## 当前最优算子

- 版本：`p64_pair_wave_reverse`
- 位置：`runs/p64-develop/sources/p64_pair_wave_reverse.py`
- P3 约 0.911×；其他 shape 与 p60 一致。

## 计时（µs，同轮 validate）

| case | p64 | k_offset | lengths_prefetch |
|---|---|---|---|
| P1 | 14.63 | 14.67 | 14.61 |
| P2 | 230.90 | 268.65 | 242.66 |
| P3 | 434.43 | 502.74 | 462.61 |
| P4 | 20.06 | 20.15 | 19.80 |
| P5 | 18.93 | 18.88 | 18.81 |
| P6 | 19.03 | 19.15 | 19.22 |
| P7 | 19.38 | 19.24 | 19.20 |
| P8 | 19.12 | 19.30 | 19.24 |

## 证据

- `raw/`：P1–P8 日志与复测、P2/P3 edge、三份 P3 ASC、lowering 日志、
  P3 trace 日志与解析结果
- `sources/`：p64_pair_wave_reverse.py、p67_k_offset.py、p67_lengths_prefetch.py
