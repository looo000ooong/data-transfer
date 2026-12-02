# p51 RESULT

## 结论

- `p51_refine_fused` 与 `p51_refine_operands` P1–P8 精度全过，P2/P3 边界全过。
- 两者都没有收益：P2 +4.27% / +0.36%，P3 +4.72% / +0.94%（相对同轮 p50）。
- P1/P7/P8 在噪声内；设备融合核时间不变（P4 busy 5.28、P6 16.93 µs）。
- ASC 确认 `chistv2` 与 `vcmps_le` 同 VF、扫描直接使用 `iv`；回退来自调度，
  不是融合未生效。
- **保留 `p50_hist_register` 为当前最优。**

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p50 轮）：P1 1.49、P2 0.944、P3 0.899、P5 0.863、
  P6 1.21（复测）、P7 0.921、P8 0.908；P4 受争用不可用。

## 计时（µs，同轮对照）

| case | p50_hist_register | p51_refine_fused | p51_refine_operands |
|---|---|---|---|
| P1 | 14.69 / 14.50 | 14.63 | 14.58 |
| P2 | 231.62 / 230.89 | 241.51 | 231.72 |
| P3 | 441.50 / 440.27 | 462.37 | 444.39 |
| P7 | 21.69 / 21.98 | 21.75 | 21.84 |
| P8 | 21.62 / 21.82 | 21.47 | 21.88 |

P4/P5/P6 本轮墙钟受设备争用影响，见 ROUND_p51.md。

## 证据

- `raw/`：P1–P8 日志、P2/P3 复测与边界、两份 P3/P6 ASC、progress.txt
- `sources/`：3 个变体源码
