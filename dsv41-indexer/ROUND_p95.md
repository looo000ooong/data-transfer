# p95 轮次：P7 单独优化最终 4K 归并

来源：`todo/p95/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

## 1. 结论先行

1. `p95_merge_bucket` 以 p92 为底，只把最终归并换成 p90 的精确选择：
   两次 7 位遍历定位高 14 位阈值桶，压缩桶内键后用低 18 位精排并取
   并列配额；八个局部选择器仍走 p92 四轮字节 radix。score、缓冲、
   两道交接、动态长度、FP32 分数与升序索引沿用 p92。
2. **归并确实略快，但整核收益在噪声内**：
   - 预分配：p95_bound 15.01/14.94 µs，p92_bound 15.04/14.97
     （**−0.14%/−0.19%**）；
   - 公开：p95_public 20.65/20.44，p92_public 20.53/20.34
     （**+0.56%/+0.50%**）。
3. **公开入口仍明显慢于当前**：p95_public 相对 current 18.56/18.51
   慢 **+11.2%/+10.4%**；预分配 p95_bound 比 current 快 19.1%/19.3%，
   但该收益被公开路径开销抵消（与 p93/p94 一致）。
4. **PMU**：p92 task 18.13 µs → p95 17.91 µs（−0.22，−1.2%）；
   AIV0 17.41/vec 8.36 → 17.24/8.06；其余分片 AIV 约 13.04→13.15、
   vec 约 5.0 不变。归并缩短只削 AIV0 的 0.17 µs，其余分片略升，
   净收益很小。
5. **不晋升、不跑 `--full`**：归并不是整核的关键路径；AIV0 虽最长，
   但缩短它对 task 的传导只有约 0.2 µs，且被公开路径开销掩盖。
6. 精度全过：动态长度、分片边界、负分数、全等并列、跨分片 FP32
   近分并列、padding、输出持有。ASC sha `1168bd9b…` 与 README 一致。

## 2. 精度

- `P7-a.log`：current、p92_public、p95_public 全部 `correctness: pass`。
- `cross_shard_near_ties: pass`：构造跨分片 FP32 近分并列，p92/p95
  的索引与 FP32 值都与独立参考逐位一致。
- `live_lengths`、`output_ownership`、`ties`、`signed` 全 pass；
  动态长度 0/1/511/512/513/4095/4096/4097/28673/32767/32768。
- `P7-lower.log`：Handoff 8 写回 [712,731]、到达 [750]、等待 [753]、
  读回 [778,868]；Handoff 9 写回 [875,876,905,909]、到达 [914]、
  等待 [917]、读回 [924,925]（零基）。

## 3. 计时（µs，p50 / p90，20 次/样本，16 轮）

| 路径 | 轮 a p50 | 轮 b p50 | 轮 a p90 | 轮 b p90 |
|---|---:|---:|---:|---:|
| current | 18.56 | 18.51 | 19.57 | 18.74 |
| p92_public | 20.53 | 20.34 | 21.07 | 20.65 |
| p95_public | 20.65 | 20.44 | 21.84 | 20.82 |
| p92_bound | 15.04 | 14.97 | 15.23 | 15.13 |
| p95_bound | **15.01** | **14.94** | 15.29 | 15.09 |
| CANN | 17.77 | 18.44 | 18.72 | 18.95 |

- p95_bound 相对 p92_bound：−0.14%/−0.19%。
- p95_public 相对 p92_public：+0.56%/+0.50%。
- p95_public 相对 current：+11.2%/+10.4%。
- p95_bound 相对 current：−19.1%/−19.3%。
- CANN/ours（p95_bound）：1.184/1.234；（p95_public）：0.861/0.902。

## 4. PMU（`main_kernel`，设备 5，1650 MHz）

| 变体 | task µs | AIV0 time | AIV0 vec | 其余分片 AIV | 其余 vec |
|---|---:|---:|---:|---:|---:|
| p92 | 18.13 | 17.41 | 8.36 | 13.04–13.05 | 4.73–5.06 |
| p95 | **17.91** | 17.24 | 8.06 | 13.15 | 4.75–5.08 |

- 归并缩短只削 AIV0 约 0.17 µs、vec 约 0.30 µs；其余分片 AIV 略升
  约 0.11 µs，净 task −0.22 µs。
- AIV0 仍是最长 AIV，但 task 与 AIV0 的差约 0.7 µs，缩短归并不能
  线性传导到整核。
- PMU task 比墙钟（bound 15.01）高约 3 µs（replay 开销），只作相对比较。

## 5. 归因

- 4096 个候选的最终归并本身已不是主要成本；p90 桶选择相对 p92
  四轮字节 radix 只快约 0.2 µs。
- 预分配路径的 19% 领先主要来自 p92 融合核本身，而不是本轮归并改动。
- 公开入口的约 5 µs 额外开销（视图创建、stream/capture 查询、缓存
  查找）仍是 P6–P8 的主要障碍；p95 没有改变这一点。
- 下一轮若继续 P6–P8，应优先压公开路径开销，或直接采用调用方显式
  绑定工作区的 prepared 接口；继续改归并的收益已接近零。

## 6. 生成代码

| 项 | SHA256 |
|---|---|
| `p95_merge_bucket.py` | `88c2b279f870675be2261bd65cee2da4ecbbaedb8f2fde957eb87381bf080892` |
| `P7.asc` | `1168bd9b0497a9033d7b0d8d23e698a26bd0f3e0de52c4db4741c5b203535cd7` |
| `p92_long_radix8.py` | `6bd313110e659ff04e4a1a19c0f7fe3b04ca5bf4e14524195f61cda1dd42be19` |

- 候选 ASC 与 README 预验证一致。

## 7. 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`

## 8. 产物

- `runs/p95-develop/raw/`：环境、哈希、lower、P7 ASC、P7 两轮、
  p92/p95 两组 PMU CSV 与日志
- `runs/p95-develop/sources/p95_merge_bucket.py`
- `runs/p95-develop/build.py`、`measure.py`
- `RESULT.md`、`summary.json`
