# p57 RESULT

## 结论

- P4/P5 三路径精度全过；P1–P8 控制组全过。
- 开销分层（µs，p50）：
  - P4：wrapped 21.57 → bound 12.83 → reused 7.47；
  - P5：wrapped 22.99 → bound 12.99 → reused 10.00。
- 设备核三条路径一致（P4 6.3–6.9、P5 10.0–10.5 µs），差异全在 host。
- 建议：优先 shape 专用绑定（bound）；调用方可持有 workspace 时用 reused。
- 交付仍为 `p50_hist_register`，本轮不改正式入口。

## 当前最优算子

- 版本：`p50_hist_register`
- 位置：`runs/p50-develop/sources/p50_hist_register.py`
- 性能比（CANN/ours，p57 同轮）：P1 1.374、P2 0.942、P3 0.895、
  P4 1.011、P5 0.836、P6 0.724*、P7 1.009、P8 0.908。`*` P6 受争用。

## 开销（µs，p50）

| case | wrapped | bound | reused |
|---|---|---|---|
| P4 | 21.57 | 12.83 | 7.47 |
| P5 | 22.99 | 12.99 | 10.00 |

## 证据

- `raw/`：P4/P5 三路径日志、P1–P8 控制、六份 trace_view.json
- `sources/`：decode_submit.py
