# p57 轮次：P4/P5 的封装、分配与提交开销

来源：`todo/p57/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **三条路径精度全过**：P4/P5 的 `wrapped`、`bound`、`reused` 均通过独立
   top-k 参考；P1–P8 控制组也全过。
2. **开销分层明确**（µs，p50）：
   - P4：wrapped 21.57 → bound **12.83** → reused **7.47**；
   - P5：wrapped 22.99 → bound **12.99** → reused **10.00**。
   - `bound` 提前完成输入视图与 JIT 绑定（仍分配输出）省约 8.6–10.0 µs；
     `reused` 再复用输出缓冲，P4 再省 5.4、P5 再省 3.0 µs。
3. **设备核完全不变**：单次 trace 中 P4 两个 `main_kernel` 合计
   6.3–6.9 µs、P5 10.0–10.5 µs，三条路径一致。所有差异都在 host 侧。
4. **结论**：P4/P5 的差距主要是封装/分配/提交开销。优先做 shape 专用绑定
   （`bound` 已可把 P4 降到 12.8、P5 降到 13.0）；若调用方可持有 workspace，
   `reused` 可到 P4 7.5、P5 10.0 µs。
5. 交付仍为 `p50_hist_register`；本轮不改正式入口。

## 2. 精度

| case | wrapped | bound | reused |
|---|---|---|---|
| P4 | pass | pass | pass |
| P5 | pass | pass | pass |

P1–P8 控制组：全部 pass。

## 3. 计时（µs，p50 / p90）

| case | wrapped | bound | reused |
|---|---|---|---|
| P4 | 21.57 / 22.23 | 12.83 / 13.20 | 7.47 / 7.64 |
| P5 | 22.99 / 24.10 | 12.99 / 13.19 | 10.00 / 10.05 |

- `bound` 相对 wrapped：P4 −8.74 µs（−40.5%）、P5 −10.00 µs（−43.5%）。
- `reused` 相对 bound：P4 −5.36 µs、P5 −2.99 µs。

## 4. 设备 trace（单次调用，`main_kernel` 两段，µs）

| case | wrapped | bound | reused |
|---|---|---|---|
| P4 | 3.66 + 3.20 | 3.11 + 3.13 | 3.65 + 3.15 |
| P5 | 7.32 + 3.54 | 6.34 + 3.71 | 6.93 + 3.57 |

- 三条路径的设备段一致，确认差异来自 host 准备/分配/提交。
- 带 profiler 的单次间隔只用于定位，不能直接与普通循环 p50 相减。

## 5. P1–P8 控制组（µs）

| case | ours | CANN | 性能比 |
|---|---|---|---|
| P1 | 14.59 | 20.05 | 1.374 |
| P2 | 231.38 | 218.02 | 0.942 |
| P3 | 441.41 | 394.90 | 0.895 |
| P4 | 20.90 | 21.12 | 1.011 |
| P5 | 23.97 | 20.04 | 0.836 |
| P6 | 31.74* | 22.97 | 0.724* |
| P7 | 21.78 | 21.97 | 1.009 |
| P8 | 21.58 | 19.59 | 0.908 |

- `*` P6 本轮受争用，绝对值不可用。

## 6. 产物

- `runs/p57-develop/sources/`：decode_submit.py
- `runs/p57-develop/raw/`：P4/P5 三条路径日志、P1–P8 控制、六份
  `trace_view.json`、progress.txt
