# p55 轮次：独立选择器的横向 max 规约

来源：`todo/p55/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5`（P5/P7 首轮受争用，设备 5 连跑两轮）。

## 1. 结论先行

1. **`p55_decode_lane_max` 精度全过**：P1–P8 与 ties（并列 + 64 边界）全部通过。
2. **性能中性，没有兑现 P5/P7 的缺口**：
   - P5 23.79 vs 23.58（+0.86%），CANN 18.82，性能比 0.798；
   - P7 21.75 vs 21.79（−0.22%），CANN 19.88，性能比 0.912；
   - P1–P4/P6/P8 均在噪声内。
3. **ASC 确认改动生效**：P5/P7 扫描循环内只有 `vmax(macc, x)`，
   单次 `vcmax(macc)` 在循环之后；P7 的 512 次横向规约降为 1 次。
4. **P5 的差距不在选择器本体**：设备 trace 显示 score 6.11/6.09 µs、
   topk 3.18 µs、busy 9.29 µs，但 span 90.4 µs；P7 为 score 6.16/6.14、
   topk 10.27、busy 16.42、span 89.91。P5 的墙钟主要由 launch/host 间隔决定，
   不是 top-k 计算。
5. **结论：保留 `p50_hist_register`；横向 max 规约不是 P5/P7 的瓶颈。**

## 2. 精度

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | ties |
|---|---|---|---|---|---|---|---|---|---|
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p55_decode_lane_max | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## 3. 计时（µs，同轮对照）

| case | p50_hist_register | p55_decode_lane_max | 变化 | CANN | 控制组性能比 |
|---|---|---|---|---|---|
| P1 | 14.57 | 14.67 | +0.7% | 21.62 | 1.48 |
| P2 | 230.53 | 230.15 | −0.17% | 217.11 | 0.942 |
| P3 | 440.53 | 440.35 | −0.04% | 394.83 | 0.896 |
| P4 | 37.43* | 36.94* | −1.3% | 18.83 | 0.503* |
| P5 | 23.58 | 23.79 | +0.86% | 18.82 | 0.798 |
| P6 | 21.59 | 21.60 | +0.05% | 19.88 | 0.921 |
| P7 | 21.79 | 21.75 | −0.22% | 19.88 | 0.912 |
| P8 | 21.93 | 21.76 | −0.79% | 21.66 | 0.988 |

- P5/P7 取设备 5 第二轮干净值；首轮 P5 51.7/51.4、P7 32.3/31.5 为争用。
- `*` P4 本轮仍受争用，绝对值不可用。

## 4. ASC 证据（`f31c019d`）

- `p55-P5.asc`：`macc = vmax(macc, x)`（行 25），循环后
  `vsts_1st(vcmax(macc), …)`（行 28）。
- `p55-P7.asc`：`vmax(macc, x)`（行 35），循环后 `vcmax(macc)`（行 38）。
- 与 WSL `b1950fcb` 的生成代码一致；横向规约次数已按预期下降。

## 5. 设备 trace（`p55_decode_lane_max`）

| case | busy (µs) | span (µs) | score 核 (µs) | topk 单段 (µs) | topk 起点 (µs) |
|---|---|---|---|---|---|
| P5 | 9.29 | 90.40 | 6.11 / 6.09 | 3.18 | 87.22 |
| P7 | 16.42 | 89.91 | 6.16 / 6.14 | 10.27 | 79.64 |

- P5 的 span−busy ≈ 81 µs，是 launch/host 间隔；top-k 仅 3.18 µs。
- P7 的 top-k 10.27 µs，与 p50/p51 的 10.6–10.8 同量级，规约改动未改变设备段。

## 6. 产物

- `runs/p55-develop/sources/`：p50_hist_register.py、p55_decode_lane_max.py
- `runs/p55-develop/raw/`：P1–P8 日志、P5/P7 两轮复测、ties、
  `p55-P5.asc`、`p55-P7.asc`、progress.txt
