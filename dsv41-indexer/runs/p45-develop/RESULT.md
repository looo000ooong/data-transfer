# p45 RESULT — 设备调用链与融合收益核对

工作机 162，TileLang f31c019d，ASCEND_RT_VISIBLE_DEVICES=4。
候选冻结为 p43 `hybrid`；CANN 为 ops-transformer 9.2.0。

## 设备区间并集 / 首尾 span（µs）

| case | ours busy | ours span | CANN busy | CANN span | 性能比 (CANN/ours) |
|---|---|---|---|---|---|
| P1 | 23.38 | 42.0 | 15.94 | 15.94 | 0.68 |
| P2 | 234.0 | 328.9 | 213.5 | 213.5 | 0.91 |
| P3 | 452.7 | 540.2 | 362.4 | 362.4 | 0.80 |
| P4 | 5.70 | 56.3 | 9.77 | 9.77 | 1.72 |
| P5 | 9.25 | 72.6 | 11.00 | 11.00 | 1.19 |
| P6 | 17.39 | 57.2 | 16.84 | 16.84 | 0.97 |
| P7 | 17.35 | 61.5 | 16.27 | 16.27 | 0.94 |
| P8 | 17.13 | 53.7 | 15.74 | 15.74 | 0.92 |

## 关键结论

1. 我们的调用固定 3 个 `main_kernel` launch；CANN 是 1 个
   `LightningIndexerV2`（2 stream）。span−busy 就是 launch 间隔。
2. P1：三个 kernel 15.86 / 15.88 / 7.49 µs，最后是 top-k；去掉它可回到
   ~15.9 µs，与 CANN 持平。
3. P2：融合 kernel 的 AIC/AIV 各约 230.6 µs，设备 busy 234.0 µs，已完全重叠。
4. P4/P5：设备时间已优于 CANN，墙钟差来自 launch 间隔（50.6 / 63.4 µs），
   不应再做融合。
5. P6：top-k 单段 10.98 µs，是最大分段。

## 产物

- `raw/device_summary.json`：逐例 busy/span/kernel 分解/性能比。
- 原始 trace 在 `/home/w00933195/p45-traces/`（约 4.5 MB，未入仓）。
