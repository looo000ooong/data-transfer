# p50 RESULT

## 结论

- `p50_hist_register` P1–P8 精度全过，P2 −2.76%、P3 −3.64%，为当前最优。
- `p50_packed_guard` P2/P3 精度通过，但计时收益在噪声内（−0.29%）。
- 4B lengths 失败与行映射无关：P3 ASC 中 `cl_pack` 用 `sid*64`、
  `out_idx/out_val` 用 `sid*512`，两路 AIV 处理相邻行，与 WSL 证据一致。
- P3 InstrTimeline：474.08 µs / 28 blocks / 56 mix；VF 22.6% 指令时间。
- 设备 busy：P4 5.0、P5 9.0、P6 16.9、P8 16.5 µs；长 decode topk 单段 10.6–10.7 µs。
- P4 墙钟受设备争用影响（34–48 µs，p49 为 21.3），比值不可用。

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours）：P1 1.49、P2 0.944、P3 0.899、P5 0.863、
  P6 1.21（复测）、P7 0.921、P8 0.908；P4 本轮不可用。

## 计时（µs）

| case | p48_control | p50_hist_register | CANN |
|---|---|---|---|
| P1 | 14.55 | 14.65 | 21.87 |
| P2 | 237.21 | 230.67 | 217.88 |
| P3 | 456.73 | 440.10 | 395.76 |
| P5 | 23.91 | 24.40 | 21.05 |
| P6 | 23.91* | 23.91* | 29.00* |
| P7 | 21.78 | 21.77 | 20.04 |
| P8 | 21.94 | 21.83 | 19.82 |

`*` 复测值；P4 受争用影响见 ROUND_p50.md。

## 证据

- `raw/`：P1–P8 日志、P2/P3 guard 与边界、P3 InstrTimeline OpBasicInfo、
  `p50_packed_instr-P3.asc`、`p50_hist_register-P3.asc`
- `sources/`：4 个变体源码
