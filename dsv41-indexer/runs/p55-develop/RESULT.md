# p55 RESULT

## 结论

- `p55_decode_lane_max` P1–P8 与 ties 精度全过。
- 性能中性：P5 +0.86%（23.79 vs 23.58）、P7 −0.22%（21.75 vs 21.79）；
  其余在噪声内。
- ASC 确认扫描内只有 `vmax`、循环后单次 `vcmax`；P7 的 512 次横向规约降为 1 次。
- P5 差距不在选择器：设备 busy 9.29 µs（score 6.11/6.09 + topk 3.18），
  span 90.4 µs，主要是 launch/host 间隔。P7 busy 16.42（topk 10.27）。
- **保留 `p50_hist_register` 为当前最优。**

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p55 同轮）：P1 1.48、P2 0.942、P3 0.896、
  P4 0.503*、P5 0.798、P6 0.921、P7 0.912、P8 0.988。
  `*` P4 受设备争用。

## 计时（µs，同轮对照）

| case | p50_hist_register | p55_decode_lane_max |
|---|---|---|
| P1 | 14.57 | 14.67 |
| P2 | 230.53 | 230.15 |
| P3 | 440.53 | 440.35 |
| P5 | 23.58 | 23.79 |
| P6 | 21.59 | 21.60 |
| P7 | 21.79 | 21.75 |
| P8 | 21.93 | 21.76 |

## 证据

- `raw/`：P1–P8 日志、P5/P7 两轮复测、ties、P5/P7 ASC
- `sources/`：2 个变体源码
