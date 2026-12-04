# p87 RESULT

## 结论

- 候选 `p87_bucket32` 在 p80 的 P3 长行选择路径上，用前三轮 radix 找到
  第 512 名所在的高 14 位桶，压缩该桶后只在压缩缓冲上做三轮低 18 位
  精排；score、N128、FP32 Fixpipe、双槽与实时长度沿用 p80。
- **精度全过**：标准 P3、实时长度原地更新、有符号/全零/近并列/边界、
  CPU 桶参考（小桶、大桶、并列、补齐）、设备端大桶与跨桶选取。
- **比 p80 快约 3%，但仍慢于 CANN**：
  - 轮 a：p80 395.84，候选 384.32（**−2.91%**），CANN 362.64；
  - 轮 b：p80 395.86，候选 383.98（**−3.00%**），CANN 364.83。
  - p90 同向：候选 384.64/384.61，p80 396.34/396.06，CANN
    364.15/365.31。
- **PMU 显示收益来自 AIV Vec**：每核中位 AIV Vec 290.17→266.31 µs
  （−23.9 µs），task 402.61→387.88 µs；但 Fixpipe 反而
  232.21→247.40 µs（+15.2 µs），抵消了一部分墙钟收益。
- **不晋升**：README 要求 p50/p90 同时领先 p80 和 CANN；候选只领先
  p80，两轮仍落后 CANN 约 5–6%。当前最优不变。

## 计时（µs，p50 / p90，20 次/样本，16 轮）

| 变体 | 轮 a p50 | 轮 a p90 | 轮 b p50 | 轮 b p90 | 相对 p80 |
|---|---:|---:|---:|---:|---:|
| `p80` | 395.84 | 396.34 | 395.86 | 396.06 | 1.000 |
| `p87_bucket32` | 384.32 | 384.64 | 383.98 | 384.61 | **−2.91% / −3.00%** |
| CANN | 362.64 | 364.15 | 364.83 | 365.31 | — |

- 两轮均在设备 5 完成；设备 4 的 P3-a 触发 507035 后换卡重跑整组。
- CANN/ours（候选）：0.944 / 0.950；CANN/ours（p80）：0.916 / 0.922。

## PMU（`main_kernel`，28 AIC / 56 AIV，设备 5）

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

## 生成代码

| 变体 | ASC SHA256 |
|---|---|
| `p80` | `9a6dc48e13811209dcbf3c9f1469344a10ea2ee38782a9208281cd1bf0d74bdb` |
| `p87_bucket32` | `5dfad67a4efcad37cdca286e71499464cee447a178a22be14eea6985a2ccc1e2` |

- 与 README 预验证一致；候选源码 SHA256
  `77f846d4a908f7504e2024a96966b8cba8299ea0e41090adc09cae014f8023e2`。

## 当前最优

- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余：`p80_live_qresident.py`
- 本轮不晋升。

## 证据

- `raw/environment.log`、`raw/run.log`
- `raw/P3-p80.asc`、`raw/P3-p87_bucket32.asc`、`raw/asc.sha256`、
  `raw/sources.sha256`、`raw/P3-lower.log`
- `raw/P3-a.log`、`raw/P3-b.log`
- `raw/p87_bucket32-edge.log`、`raw/p87_bucket32-signed.log`、
  `raw/p87_bucket32-bucket.log`
- `raw/pmu-*/` 的 `OpBasicInfo.csv`、`PipeUtilization.csv`、`Memory.csv`
  与 `pmu-*.log`
- `sources/p87_bucket32.py`

## 补充分析

- P3 的 Roofline / MFU / BWU 判读见 `P3_ROOFLINE.md`：Cube MFU
  45.2%（wall）/ 94.3%（active），HBM BWU 60.0%，AI 177.8 FLOP/B；
  瓶颈是 GEMM 之后的 Fixpipe 交接与 AIV 选择流水，不是 Cube 计算或
  HBM 带宽。
