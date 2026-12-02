# p56 轮次：P4 score 核的列分片

来源：`todo/p56/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`。

## 1. 结论先行

1. **`p56_p4_n128` 精度全过**：P4 dense score 与 CPU 参考一致
   （max_abs_error 3.05e-5，2048 列全覆盖），P1–P8 独立精度全过。
2. **P4 端到端中性**：21.42 vs 21.39 µs（+0.15%），CANN 18.73，
   性能比 0.876；其余用例均在噪声内。
3. **score 核没有变快，反而略慢**：设备 trace 中候选 score 2.96/2.93 µs，
   对照 2.73/2.70 µs；topk 2.84 vs 2.72；busy 5.8 vs 5.44 µs。
   16 个 Cube block 各做一次 MMAD 的收益，被更多 Q/weights 读取与固定开销抵消。
4. **结论：P4 保留 256 列 tile；不进入 64 列/28 核的第二阶段。**

## 2. 精度

| 变体 | P4 dense | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p56_p4_n128 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- dense：2048 列全部与 CPU 参考比较，最大绝对误差 3.05e-5。

## 3. 计时（µs，同轮对照）

| case | p50_hist_register | p56_p4_n128 | 变化 | CANN | 控制组性能比 |
|---|---|---|---|---|---|
| P4 | 21.39 | 21.42 | +0.15% | 18.73 | 0.876 |
| P5 | 24.44 | 24.61 | +0.70% | 25.94 | 1.054 |
| P7 | 21.84 | 21.84 | 0.00% | 19.57 | 0.896 |
| P1 | 14.64 | 14.66 | +0.14% | 21.99 | 1.50 |
| P2 | 231.27 | 230.67 | −0.26% | 217.98 | 0.945 |
| P3 | 440.48 | 440.78 | +0.07% | 396.03 | 0.899 |
| P6 | 21.94 | 22.05 | +0.50% | 21.72 | 0.985 |
| P8 | 22.01 | 22.04 | +0.14% | 19.58 | 0.889 |

## 4. 设备 trace（P4）

| 版本 | busy (µs) | span (µs) | score 核 (µs) | topk 单段 (µs) | topk 起点 (µs) |
|---|---|---|---|---|---|
| p50_hist_register | 5.44 | 77.59 | 2.73 / 2.70 | 2.72 | 74.88 |
| p56_p4_n128 | 5.80 | 82.27 | 2.96 / 2.93 | 2.84 | 79.43 |

- 候选把活跃 Cube block 从 8 增到 16，但 score 关键路径反而增加约 0.23 µs。
- P4 的墙钟仍主要由 span−busy（约 72–76 µs）的 launch/host 间隔决定。

## 5. 产物

- `runs/p56-develop/sources/`：p50_hist_register.py、p56_p4_n128.py
- `runs/p56-develop/raw/`：P4 dense 校验、P1–P8 日志、progress.txt
