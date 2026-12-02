# p56 RESULT

## 结论

- `p56_p4_n128` 精度全过：P4 dense score 2048 列 max_abs_error 3.05e-5；
  P1–P8 独立精度全过。
- P4 端到端中性：21.42 vs 21.39 µs（+0.15%），CANN 18.73，性能比 0.876。
- score 核反而略慢：候选 2.96/2.93 µs vs 对照 2.73/2.70；busy 5.8 vs 5.44。
  16 个 Cube block 的并行收益被更多 Q/weights 读取与固定开销抵消。
- **P4 保留 256 列 tile；不进入 64 列/28 核第二阶段。**
- **P5 提交开销诊断**：wrapped 23.31 µs vs prepared 10.12 µs；设备段
  9.73 vs 10.13 µs，差距全在 host 准备/提交。P5 的 0.798× 主要是可省开销，
  正式路径复用 workspace 后有接近 10.1 µs（约 1.86×）的潜力。

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p56 同轮）：P1 1.50、P2 0.945、P3 0.899、
  P4 0.876、P5 1.054、P6 0.985、P7 0.896、P8 0.889。

## 计时（µs，同轮对照）

| case | p50_hist_register | p56_p4_n128 |
|---|---|---|
| P4 | 21.39 | 21.42 |
| P5 | 24.44 | 24.61 |
| P7 | 21.84 | 21.84 |
| P2 | 231.27 | 230.67 |
| P3 | 440.48 | 440.78 |

## 证据

- `raw/`：P4 dense 校验、P1–P8 日志、progress.txt
- `sources/`：2 个变体源码
