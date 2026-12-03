# p73 RESULT

## 结论

- 两候选 P1–P8 与 P3/P2 edge 全过。
- `p73_visible_loop`（可见长度驱动循环）中性：
  P3 419.59→419.56（−0.01%），复测 420.23→419.81（−0.10%）；
  P2 218.96→220.86（+0.87%），复测 218.58→220.79（+1.01%）。
- `p73_visible_offset`（动态循环 + enable_offset）回退：
  P3 +0.58%/+0.55%；P2 **+18.9%/+19.3%**（260.39/260.72）。
- ASC：loop 为 `kt < visible_tiles`；offset 为 `kt < visible_tiles+2`，
  先发 K[kt] DMA、再算 K[kt−1] 一路 GEMM；lowering 报 `k_l1`/`acc`/`lg`
  non-affine 版本计算告警。
- **两候选都不晋升，保留 `p70_p2_n256_stage3`。**

## 当前最优算子

- 版本：`p70_p2_n256_stage3`
- 位置：`runs/p71-develop/sources/p70_p2_n256_stage3.py`
- 性能比（CANN/ours）：P2 约 0.994、P3 约 0.940（p71 同轮基准）。

## 计时（µs，同轮 validate，p50）

| case | base | visible_loop | visible_offset | CANN |
|---|---|---|---|---|
| P1 | 14.49 | 14.47 | 14.49 | 18.38 |
| P2 | 218.96 | 220.86 | 260.39 | 217.21 |
| P3 | 419.59 | 419.56 | 422.03 | 398.77 |
| P4 | 19.39 | 19.36 | 19.55 | 19.36 |
| P5 | 19.08 | 19.00 | 19.20 | 17.72 |
| P6 | 19.28 | 19.21 | 19.09 | 19.89 |
| P7 | 19.18 | 19.12 | 19.29 | 20.77 |
| P8 | 19.27 | 19.19 | 19.11 | 20.17 |

P3 复测：420.23 / 419.81 / 422.54（CANN 399.84）。
P2 复测：218.58 / 220.79 / 260.72（CANN 218.05）。

## 证据

- `raw/`：P1–P8 日志（含 CANN）、P3 两轮复测、P2 复测、P3/P2 edge、
  四份 ASC、lowering 日志、build 日志与进度
- `sources/`：p70_p2_n256_stage3.py、p73_visible_loop.py、p73_visible_offset.py
- ASC：loop-P3 33882 B、offset-P3 34171 B、loop-P2 32007 B、offset-P2 31708 B
