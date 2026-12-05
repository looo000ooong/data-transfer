# p96 轮次：P7 融合 decode 移植 PR33 字节筛选

来源：`todo/p96/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

## 1. 结论先行

1. `p96_pr33_exact` 从 p92 单提交融合核出发，同时替换八个局部选择和
   最终归并：对原始 FP32 排序键取高 16 位，用两轮字节累计直方图找
   阈值桶，压缩桶内键后用剩余位精排；保留原始 FP32 分数、相同分数按
   原索引保留配额。score、GM 工作区、flag 8/9 交接沿用 p92。
2. **预绑定 kernel 明显变快**：
   - 轮 a：p96_bound **13.30** µs，p92_bound 14.99（**−11.3%**）；
   - 轮 b：p96_bound **13.04** µs，p92_bound 15.04（**−13.3%**）。
   - 相对 current（19.10/18.54）快 **30.4%/29.7%**；
     CANN/ours 1.338/1.421。
3. **公开入口没有收益**：p96_public 20.89/20.44 µs，p92_public
   20.81/20.47（+0.34%/−0.14%），相对 current 慢 **+9.3%/+10.3%**。
4. **公开入口已是 host-bound**：p96_bound 13.30 与 p96_public 20.89
   相差约 7.6 µs；p92 的 bound→public 差约 5.8 µs。kernel 省下的
   1.7–2.0 µs 被公开路径的分配、视图和提交开销完全掩盖。这也解释了
   p94/p95 公开入口为何看不到 kernel 收益。
5. **PMU**：p92 task 18.34 µs → p96 16.90 µs（−1.45，−7.9%）；
   AIV0 17.66/vec 8.40 → 16.21/6.51；其余分片 AIV 约 13.30/vec 5.0
   → 12.87/vec 3.9。局部选择 vec 约 −1.1 µs，归并 vec 约 −1.9 µs。
6. **不晋升、不跑 `--full`**：README 要求公开入口稳定快于当前才做
   晋升回归，本轮未满足。但 p96 是目前 P6–P8 最强的 kernel，下一轮
   应把它接到低开销的 prepared/绑定接口，而不是继续改选择算法。
7. 精度全过：动态长度、分片边界、带符号分数、全等并列、跨分片 FP32
   近分、padding、输出持有。ASC sha `f0c8b40a…` 与 README 一致。

## 2. 精度

- `cpu-exact.log`：PR33 风格 16 位前缀、256 lane 补齐与 FP32 精确
  截断/配额模型通过（近分、负值、正负零、随机、混合前缀）。
- `P7-a.log`：current、p92_public、p96_public 全部 `correctness: pass`。
- `cross_shard_near_ties: pass`；`live_lengths`、`output_ownership`、
  `ties`、`signed` 全 pass；动态长度 0/1/511/512/513/4095/4096/
  4097/28673/32767/32768。
- `P7-lower.log`：Handoff 8 写回 [963,982]、到达 [1001]、等待 [1004]、
  读回 [1009,1015]；Handoff 9 写回 [1236,1242,1248,1254]、到达
  [1259]、等待 [1262]、读回 [1269,1270]（零基）。

## 3. 计时（µs，p50 / p90，20 次/样本，16 轮）

| 路径 | 轮 a p50 | 轮 b p50 | 轮 a p90 | 轮 b p90 |
|---|---:|---:|---:|---:|
| current | 19.10 | 18.54 | 19.55 | 18.83 |
| p92_public | 20.81 | 20.47 | 21.32 | 20.73 |
| p96_public | 20.89 | 20.44 | 21.86 | 20.67 |
| p92_bound | 14.99 | 15.04 | 15.13 | 15.09 |
| p96_bound | **13.30** | **13.04** | 13.56 | 13.09 |
| CANN | 17.79 | 18.52 | 18.91 | 18.78 |

- p96_bound 相对 p92_bound：−11.3%/−13.3%。
- p96_public 相对 p92_public：+0.34%/−0.14%。
- p96_public 相对 current：+9.3%/+10.3%。
- p96_bound 相对 current：−30.4%/−29.7%。
- CANN/ours（p96_bound）：1.338/1.421；（p96_public）：0.852/0.906。

## 4. PMU（`main_kernel`，设备 5，1650 MHz）

| 变体 | task µs | AIV0 time | AIV0 vec | 其余分片 AIV | 其余 vec |
|---|---:|---:|---:|---:|---:|
| p92 | 18.34 | 17.66 | 8.40 | 13.30 | 4.74–5.06 |
| p96 | **16.90** | 16.21 | 6.51 | 12.87 | 3.65–4.24 |

- task −1.45 µs；AIV0 vec −1.89，其余分片 vec 约 −1.1。
- 局部选择与归并都受益于两轮字节直方图 + 桶内精排。
- PMU task 比 bound 墙钟高约 3–4 µs（replay 开销），只作相对比较。

## 5. 归因

- p96 的 kernel 收益是真实的（bound −11% 至 −13%，PMU −1.45 µs）。
- 公开入口约 20 µs 已是 host-bound：分配、视图、参数检查和提交开销
  高于 device 执行时间，kernel 再快也不会体现在公开 p50 上。
- 要让 p96 兑现，必须使用 prepared/绑定接口（调用方持有工作区，
  每次只更新 lengths 与输出），或把公开路径的 host 开销压到 device
  时间以下。
- 继续改选择算法（p95 归并、p96 局部+归并）已把 kernel 压到 13 µs；
  下一步的瓶颈明确在 host 侧。

## 6. 生成代码

| 项 | SHA256 |
|---|---|
| `p96_pr33_exact.py` | `980d3c4c9223815dc689832457c30dba2f7e1f8e70292b1035efb92c1c30075b` |
| `P7.asc` | `f0c8b40a1da36df5e80672f6ab7533cebf7c7f2bf16b88c5f301be1844d5f1fd` |
| `p92_long_radix8.py` | `6bd313110e659ff04e4a1a19c0f7fe3b04ca5bf4e14524195f61cda1dd42be19` |

- 候选 ASC 与 README 预验证一致。

## 7. 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`

## 8. 产物

- `runs/p96-develop/raw/`：环境、CPU 检查、哈希、lower、P7 ASC、
  P7 两轮、p92/p96 两组 PMU CSV 与日志
- `runs/p96-develop/sources/p96_pr33_exact.py`
- `runs/p96-develop/build.py`、`measure.py`、`check_exact.py`
- `RESULT.md`、`summary.json`
