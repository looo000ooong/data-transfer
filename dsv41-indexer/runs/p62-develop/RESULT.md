# p62 RESULT

## 结论

- `p62_compact_lengths` P1–P8 精度全过；P2/P3 的 initial、in_place_update 全过。
- 无收益且更慢：P3 440.06 → 446.29 µs（+1.43%，三轮）；P2 231.07 → 232.38
  （+0.57%，三轮）；其余在噪声内。
- P3 trace：BroadcastTo 3.84 → 3.64 µs（−0.20），但主核 433.09 → 438.20 µs
  （+5.11），AIC/AIV cycles 各 +0.97%。
- ASC 确认每行搬运 256B → 32B；更小搬运未缩短主核。
- **不晋升 p62，保留 `p60_long_decode_fast` 为当前最优。**

## 当前最优算子

- 版本：`p60_long_decode_fast`（P6–P8 快速分派；P4/P5 可用 p59 显式绑定）
- 位置：`runs/p60-develop/sources/p60_long_decode_fast.py`
- 性能比（CANN/ours，p62 同轮）：P2 0.933、P3 0.888、P4 0.995、P5 1.001、
  P6 1.012、P7 1.042、P8 1.026；P1 分母异常（22.62 µs），不作跨轮比较。

## 计时（µs，同轮 validate，P2/P3 三轮均值）

| case | p60_long_decode_fast | p62_compact_lengths |
|---|---|---|
| P1 | 14.64 | 14.66 |
| P2 | 231.07 | 232.38 |
| P3 | 440.06 | 446.29 |
| P4 | 19.71 | 19.77 |
| P5 | 18.97 | 19.02 |
| P6 | 19.26 | 19.28 |
| P7 | 19.14 | 19.25 |
| P8 | 19.33 | 19.32 |

## 证据

- `raw/`：P1–P8 日志、P2/P3 三轮日志、P2/P3 edge 日志、两份 P3 ASC、
  两份 lowering 日志、三份 P3 trace 日志与解析结果
- `sources/`：p60_long_decode_fast.py、p62_compact_lengths.py
