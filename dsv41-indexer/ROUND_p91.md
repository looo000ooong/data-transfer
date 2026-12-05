# p91 轮次：P6–P8 单提交精确分片 decode

来源：`todo/p91/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

## 1. 结论先行

1. `p91_long_sharded` 把 P6–P8 的连续 BF16 长 decode 改成单次设备提交：
   28 个 mixed block 均分 128 个 N256 score tile，Q 驻 L0A、K 单 L0B
   槽 + 双 L1 槽；同提交内 8 个 AIV 各对 4096 个连续 key 做精确 FP32
   top-512，再由一个 AIV 对最多 4096 个候选精确归并。
2. **精度全过**：P6/P7/P8 标准、P7 动态长度 0/1/511/512/513/4095/
   4096/4097/28673/32767/32768、负分数、全零并列、输出持有均 pass。
3. **性能明显回退，不晋升**：三例两轮反序都稳定慢约 13–16%。
   - P6：21.22/21.29 µs，current 18.64/18.60（**+13.9%/+14.4%**）；
   - P7：21.18/21.39 µs，current 18.72/18.71（**+13.1%/+14.3%**）；
   - P8：21.26/21.17 µs，current 18.59/18.62（**+14.3%/+13.7%**）。
4. 三例仍慢于 CANN（18.33–18.53 µs），CANN/ours 约 0.86–0.88。
5. **ASC 与 README 预验证一致**：`0c0fed97…`；两次跨核交接的写回、
   到达、等待、读回顺序已核对。
6. **P6–P8 继续沿用 p90 完整入口**（实际落到 `p80_live_qresident.py`）。

## 2. 精度

- `P6-a/b.log`、`P7-a/b.log`、`P8-a.log`：current 与 p91_integrated
  `correctness: pass`。
- `P7-a.log`：`live_lengths: pass`、`output_ownership: pass`、
  `ties: pass`、`signed: pass`。
- 分片边界 4095/4096/4097 与 32767/32768 均通过。

## 3. 计时（µs，p50 / p90，20 次/样本，16 轮）

| case | 变体 | 轮 a p50 | 轮 b p50 | 轮 a p90 | 轮 b p90 |
|---|---|---:|---:|---:|---:|
| P6 | current | 18.64 | 18.60 | 19.04 | 19.15 |
| P6 | `p91_integrated` | 21.22 | 21.29 | 21.92 | 22.36 |
| P6 | CANN | 18.41 | 18.33 | 19.20 | 19.00 |
| P7 | current | 18.72 | 18.71 | 19.30 | 19.26 |
| P7 | `p91_integrated` | 21.18 | 21.39 | 22.20 | 24.37 |
| P7 | CANN | 18.53 | 18.45 | 19.16 | 20.58 |
| P8 | current | 18.59 | 18.62 | 18.92 | 19.20 |
| P8 | `p91_integrated` | 21.26 | 21.17 | 22.19 | 21.87 |
| P8 | CANN | 18.38 | 18.45 | 19.23 | 18.93 |

- p91 相对 current：P6 +13.9%/+14.4%，P7 +13.1%/+14.3%，
  P8 +14.3%/+13.7%。
- p91 相对 CANN：P6 +15.3%/+16.1%，P7 +14.3%/+16.0%，
  P8 +15.7%/+14.7%。
- 两轮反序方向一致，差值远大于 baseline 跨轮波动（约 0.1–0.3 µs）。

## 4. 归因

- 回退不是分片边界或交接正确性问题：ASC 哈希与 README 一致，
  两次交接的 MTE3 写回/跨核到达/MTE2 等待/读回顺序均正确。
- 现有 p90 入口在 P6–P8 上走 `p80_live_qresident.py` 的单次全局选择；
  p91 把选择拆成 8 个 shard 的 FP32 top-512 再加一个 4096 候选归并。
  在 32768 个 key 上，分片选择与全局选择的总候选量相近，但多出
  8 路局部排序的固定开销和一次跨核归并，且 FP32 局部选择比 p90 的
  分桶/直方图选择更贵。三例一致的约 2.5 µs 增量与该结构开销相符。
- 本轮没有出现“有收益但未达标”的情况，因此不触发 README 中
  “优先测 FP32 局部选择或归并占比”的条件；若后续仍要推进分片，
  应先把局部选择换成 p90 的分桶选择，再评估归并成本。

## 5. 生成代码

| 项 | SHA256 |
|---|---|
| `p91_long_sharded.py` | `22282f28aba03979cf7172f4c65d1b2c10879094ae7e8b5548b0468ea1ced410` |
| `P7.asc` | `0c0fed974f1261726092d3f8906c89247899cfae3e7f964a7bf331bc832a64b6` |
| `todo/p91/indexer_fwd_v41.py` | `02c9b434de88a4d9d266ed7d460c01442d36683485cb393ba1cb8d0e0dc2e2b4` |

- 候选 ASC 与 README 预验证一致。
- `P7-lower.log`：Handoff 8 写回 [648,667]、到达 [686]、等待 [689]、
  读回 [694,820]；Handoff 9 写回 [811,815,847,855]、到达 [860]、
  等待 [863]、读回 [911,912]（均零基索引）。

## 6. 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`

## 7. 产物

- `runs/p91-develop/raw/`：环境、哈希、lower、P7 ASC、P6/P7/P8 两轮日志
- `runs/p91-develop/sources/`：`p91_long_sharded.py`
- `runs/p91-develop/indexer_fwd_v41.py`
- `RESULT.md`、`summary.json`
