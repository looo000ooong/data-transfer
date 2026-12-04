# p87 轮次：P3 只对阈值桶做 FP32 精排

来源：`todo/p87/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5（设备 4 的 P3-a
触发 507035 后换卡重跑整组）。

候选 `p87_bucket32`：在 p80 的 P3 长行选择路径上，用前三轮 radix 找到
第 512 名所在的高 14 位桶，再扫一次原行把该桶的完整键压缩到缓冲，同时
统计更小桶的键数；后续三轮按局部排名只扫描压缩缓冲，用原始低 18 位
精排。score、N128、FP32 Fixpipe、L0B/L0C/UB 双槽、短行直出和实时长度
沿用 p80。

## 1. 结论先行

1. **精度全过**：标准 P3、实时长度原地更新、有符号/全零/近并列/边界、
   CPU 桶参考（小桶、大桶、并列、补齐）、设备端大桶与跨桶选取。
2. **比 p80 快约 3%**：候选 384.32/383.98 µs，p80 395.84/395.86，
   快 **2.91%/3.00%**；p90 同向。
3. **仍慢于 CANN**：CANN 362.64/364.83 µs，候选落后约 5–6%，
   CANN/ours = 0.944/0.950。
4. **收益来自 AIV Vec**：290.17→266.31 µs（−23.9 µs）；Fixpipe 反而
   232.21→247.40 µs（+15.2 µs），抵消了部分墙钟收益。
5. **不晋升**：README 要求 p50/p90 同时领先 p80 和 CANN；候选只领先
   p80。当前最优不变。

## 2. 精度

- `P3-a.log`：p80、候选 `correctness: pass`。
- `p87_bucket32-edge.log`：`initial`、`in_place_update` pass。
- `p87_bucket32-signed.log`：有符号、全零、近并列、边界 pass。
- `p87_bucket32-bucket.log`：CPU 参考“small, large, tied and padded
  coarse buckets”通过；设备端“exact FP32 threshold, stable ties, mixed
  prefixes and large buckets”通过。

## 3. 计时（µs，p50 / p90，20 次/样本，16 轮）

| 变体 | 轮 a p50 | 轮 a p90 | 轮 b p50 | 轮 b p90 | 相对 p80 |
|---|---:|---:|---:|---:|---:|
| `p80` | 395.84 | 396.34 | 395.86 | 396.06 | 1.000 |
| `p87_bucket32` | 384.32 | 384.64 | 383.98 | 384.61 | **−2.91% / −3.00%** |
| CANN | 362.64 | 364.15 | 364.83 | 365.31 | — |

- 两轮均在设备 5 完成；设备 4 的 P3-a 触发 507035 后换卡重跑整组。
- CANN/ours（候选）：0.944 / 0.950；CANN/ours（p80）：0.916 / 0.922。
- 本轮三版同状态测量，CANN 处于冷态（362–365 µs），与 p86 一致。

## 4. PMU（`main_kernel`，28 AIC / 56 AIV，设备 5）

| 变体 | task µs | Cube (占比) | Fixpipe (占比) | MTE1 | MTE2 (占比) | AIV Vec | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p80` | 402.61 | 192.89 (47.9%) | 232.21 (57.7%) | 41.56 | 215.81 (53.6%) | 290.17 | 12357 KB |
| `p87_bucket32` | 387.88 | 192.89 (49.7%) | 247.40 (63.8%) | 40.90 | 215.08 (55.4%) | 266.31 | 12357 KB |
| CANN | 416.54 | 192.82 (46.3%) | 120.43 (28.9%) | 140.58 | 212.89 (51.1%) | 223.78 | 26081 KB |

- 选择阶段变快：AIV Vec 降 23.9 µs，与墙钟 −11.5 µs 同向。
- Fixpipe 上升 15.2 µs，说明桶压缩/精排改变了 AIV 与 Fixpipe 的重叠
  关系；Cube、MTE2、GM→L1 基本不变。
- CANN 仍是低 Fixpipe、高 MTE1 的结构；其 AIV Vec 223.78 µs 仍低于
  候选的 266.31 µs。

## 5. 生成代码

| 变体 | ASC SHA256 |
|---|---|
| `p80` | `9a6dc48e13811209dcbf3c9f1469344a10ea2ee38782a9208281cd1bf0d74bdb` |
| `p87_bucket32` | `5dfad67a4efcad37cdca286e71499464cee447a178a22be14eea6985a2ccc1e2` |

- 与 README 预验证一致；候选源码 SHA256
  `77f846d4a908f7504e2024a96966b8cba8299ea0e41090adc09cae014f8023e2`。

## 6. 判读

- 先分桶再精排确实减少了选择阶段的向量工作量，方向有效；但只压缩到
  “高 14 位桶”后仍要扫完整行一次，且压缩/scatter 抬高了 Fixpipe，
  净收益只有约 3%。
- 若要继续沿此方向，需要让压缩后精排的收益大于额外的全行扫描与
  scatter，或者把桶进一步收窄到无需回扫原行的程度。
- 与 CANN 的剩余差距仍在选择阶段：CANN AIV Vec 223.78 µs，候选
  266.31 µs；CANN 的 Fixpipe 仅 120.43 µs，说明它没有走同样重的
  L0C→UB 交接。
- 按 README，未同时领先 CANN，不接入分发、不跑 P1–P8 晋升回归。

## 7. 产物

- `runs/p87-develop/raw/`：`environment.log`、`run.log`、两版 ASC、
  `asc.sha256`、`sources.sha256`、`P3-lower.log`、`P3-a/b.log`、
  edge/signed/bucket 日志、三组 PMU CSV 与 `pmu-*.log`
- `runs/p87-develop/sources/`：`p87_bucket32.py`
- `RESULT.md`、`summary.json`
