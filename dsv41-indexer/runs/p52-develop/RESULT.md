# p52 RESULT

## 结论

- `p52_compact_tail` 精度全过：P1–P8、tail_check（并列 + 64 边界）、P2/P3 边界。
- 性能中性：P2 −0.01%、P3 +0.17%，其余在噪声内；没有收益。
- ASC 确认尾清零生效（`vcmp_ge` 掩码 + 单次 `vsts_norm`），整块清零已删除。
- 设备侧不变：P6 busy 17.04 / topk 10.85，P8 busy 16.93 / topk 10.78 µs。
- **保留 `p50_hist_register` 为当前最优。**

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p50 轮）：P1 1.49、P2 0.944、P3 0.899、P5 0.863、
  P6 1.21（复测）、P7 0.921、P8 0.908；P4 受争用不可用。

## 计时（µs，同轮对照）

| case | p50_hist_register | p52_compact_tail |
|---|---|---|
| P1 | 14.52 | 14.70 |
| P2 | 231.91 | 231.88 |
| P3 | 440.87 | 441.62 |
| P7 | 21.94 | 22.12 |
| P8 | 21.59 | 21.69 |

P4/P5/P6 受设备争用，见 ROUND_p52.md。

## 证据

- `raw/`：P1–P8 日志、P2 复测、tail_check、P2/P3 边界、P3/P6 ASC
- `sources/`：2 个变体源码
