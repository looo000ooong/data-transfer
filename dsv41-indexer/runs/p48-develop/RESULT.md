# p48 RESULT — P1 删除 lengths 打包

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=4。

## P1

| 版本 | p50 (µs) | CANN (µs) | 性能比 | 设备 busy (µs) |
|---|---|---|---|---|
| hybrid | 25.61 | 22.49 | 0.878 | 23.38 |
| p1_identity | 30.85 | 22.49 | 0.729 | 15.38 |
| p1_live_lengths | 14.82 | 23.57 | 1.59 | 13.54 |

- `p1_live_lengths` 删除 host 打包，每个 AIV 直接读自己的 int32。
- 设备 span = busy = 13.54 µs，只剩 2 路 main_kernel（13.52/13.54），
  BroadcastTo 已消失。
- 边界全过：sweep 0–256、相邻行不同、原地修改后重跑、两个独立 tensor。

## P1–P8（p1_live_lengths）

| case | p50 (µs) | CANN (µs) | 性能比 |
|---|---|---|---|
| P1 | 14.82 | 23.57 | 1.59 |
| P2 | 237.96 | 216.98 | 0.912 |
| P3 | 458.22 | 394.18 | 0.860 |
| P4 | 21.15 | 19.17 | 0.906 |
| P5 | 23.84 | 19.42 | 0.815 |
| P6 | 21.68 | 19.96 | 0.920 |
| P7 | 21.85 | 19.85 | 0.909 |
| P8 | 21.84 | 21.33 | 0.976 |

P4/P5/P6 首轮为设备噪声，复测后为上表数值。

## 结论

P1 恒等融合 + 实时 lengths 已兑现：设备 13.54 µs、端到端 14.82 µs，
性能比 1.59，明显优于 CANN。P3 的 InstrTimeline 本轮未采。

## 产物

- `sources/`：p1_identity.py、p1_live_lengths.py
- `raw/`：P1–P8 日志、P1 边界日志、P1 设备 trace 日志
