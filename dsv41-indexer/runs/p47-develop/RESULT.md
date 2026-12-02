# p47 RESULT — P1 恒等融合

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=4。

## P1

| 版本 | p50 (µs) | CANN (µs) | 性能比 | 设备 busy (µs) |
|---|---|---|---|---|
| hybrid | 25.61 | 22.49 | 0.878 | 23.38 |
| p1_identity | 30.85 | 22.49 | 0.729 | 15.38 |
| p1_identity_cached | 24.98 | 22.20 | 0.889 | 15.38 |

- `p1_identity` 精度 pass；设备任务 BroadcastTo 2.62 + main 12.73/12.76 µs，
  busy 15.38、span 168.14 µs。
- kernel 本体已达标（15.38 < CANN 15.94）；整次调用慢是因为 lengths 打包
  （BroadcastTo）和 launch 间隔。
- 把 vis/packed 缓存到调用外后 24.98 µs，略快于 hybrid。

## P1–P8（p1_identity）

| case | p50 (µs) | CANN (µs) | 性能比 |
|---|---|---|---|
| P1 | 30.85 | 22.49 | 0.729 |
| P2 | 237.91 | 217.75 | 0.915 |
| P3 | 457.87 | 397.31 | 0.868 |
| P4 | 21.77 | 19.25 | 0.884 |
| P5 | 23.72 | 20.07 | 0.846 |
| P6 | 22.61 | 19.42 | 0.859 |
| P7 | 22.03 | 21.05 | 0.955 |
| P8 | 21.67 | 20.52 | 0.947 |

P5 首次 61.54 µs 为设备噪声，复测 23.72 µs。

## 结论

p1_identity 的融合 kernel 设备时间已优于 CANN；正式采用需把 lengths 打包
移出算子调用。P2–P8 与 hybrid 同路径，精度全过。

## 产物

- `sources/`：hybrid.py、p1_identity.py、p1_identity_cached.py
- `raw/`：P1–P8 日志、P1 设备 trace 日志
