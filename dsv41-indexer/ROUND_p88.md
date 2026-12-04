# p88 轮次：从最后一轮直方图取得并列配额

来源：`todo/p88/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root）。设备 5/7；设备 4 首次
运行时出现编译/精度问题，修正后换到设备 5、7 完成。

候选 `p88_hist_quota`：以 p87 为底，用最后一轮 radix 直方图的阈值 bin
累计计数 `C` 直接算并列配额 `C - rank`，省掉阈值确定后专门数
`x > lo` 的一次整行扫描。score、N128、FP32 Fixpipe、L0B/L0C/UB 双槽、
短行直出和实时长度沿用 p87/p80。

## 1. 结论先行

1. **精度全过**：标准 P3、原地更新、有符号/全零/近并列/边界、
   CPU 桶参考、设备端大桶与跨桶选取。
2. **比 p87 快约 2.4%，比 p80 快约 5.4%**：p88 374.4–375.1 µs，
   p87 383.6–384.1，p80 395.7–396.2。
3. **仍慢于冷态 CANN**：独立进程 CANN 362.7–362.9 µs，p88 约
   374.5 µs，落后约 **3.2%**。
4. **PMU 收益落在 AIV Vec**：266.22→258.49 µs（−7.7），task
   388.26→378.53；Fixpipe 246.32→246.72 基本不变。
5. **不晋升**：候选只赢 p87，未赢冷态 CANN。当前最优不变。

## 2. 指导脚本修正

`todo/p88/build.py` 生成的候选在工作机上先遇到两个问题。未修改
`todo/p88/`，只修正工作机生成的候选源码：

1. **设备编译失败**：`bins = vci(0, "int16")` 与 `count` 做 `vcmp`。
   `vcadd` 对 int16 加宽为 int32，`vcmp_eq` 模板推导出
   `vector_s16` vs `int32x64` 冲突。把 `bins` 改为 int32 后编译通过。
2. **精度失败**：配额取成了 `max{cum | cum <= rank}`，这是阈值 bin
   的前一个 bin；阈值 bin 的累计计数应为 `min{cum | cum > rank}`。
   改为 `vcmin` 后索引顺序与 `-1` 槽位问题消失。

最终源码 SHA256 `d3d6cafa…`，ASC SHA256 `6cde696c…`；README 里未
修正版本的 ASC 为 `df105f63…`。

## 3. 精度

- `P3-a.log` / `P3-b.log` / `P3-c-cold.log`：p80、p87、候选
  `correctness: pass`。
- `p88_hist_quota-edge.log`：`initial`、`in_place_update` pass。
- `p88_hist_quota-signed.log`：有符号、全零、近并列、边界 pass。
- `p88_hist_quota-bucket.log`：CPU 参考“small, large, tied and padded
  coarse buckets”通过；设备端“exact FP32 threshold, stable ties,
  mixed prefixes and large buckets”通过。

## 4. 计时（µs，p50 / p90，20 次/样本，16 轮）

| 变体 | 轮 a p50 | 轮 b p50 | 轮 c p50 | 轮 a p90 | 轮 b p90 | 轮 c p90 |
|---|---:|---:|---:|---:|---:|---:|
| `p80` | 396.01 | 396.24 | 395.74 | 396.66 | 396.46 | 396.72 |
| `p87` | 384.06 | 383.62 | 383.97 | 384.61 | 383.80 | 384.36 |
| `p88_hist_quota` | **375.06** | **374.38** | **374.51** | **375.85** | **375.14** | **375.83** |
| CANN（配对轮，热） | 404.62 | 403.97 | 405.08 | 405.35 | 405.40 | 407.73 |
| CANN（独立进程，冷） | 362.81 | — | — | — | — | — |

- 轮 a/b 在设备 5，轮 c 在设备 7；轮 c 反序（CANN 先跑）。
- 冷态 CANN 是设备 7 单独进程的 3 个 block：362.81/362.86/362.68。
- p88 相对 p87：−2.34% / −2.41% / −2.46%；相对 p80：
  −5.29% / −5.52% / −5.36%。
- 配对轮 CANN 404–405 µs 是前序负载加热后的状态，不能作为晋升依据。

## 5. PMU（`main_kernel`，28 AIC / 56 AIV，设备 7）

| 变体 | task µs | Cube (占比) | Fixpipe (占比) | MTE1 | MTE2 (占比) | AIV Vec | AIV task | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p87` | 388.26 | 192.89 (49.7%) | 246.32 (63.4%) | 40.91 | 214.81 (55.3%) | 266.22 | 384.69 | 12357 KB |
| `p88_hist_quota` | 378.53 | 192.89 (51.0%) | 246.72 (65.2%) | 40.57 | 216.45 (57.2%) | 258.49 | 375.04 | 12357 KB |
| CANN | 417.08 | 192.82 (46.2%) | 120.44 (28.9%) | 140.58 | 212.92 (51.1%) | 223.87 | 414.35 | 26081 KB |

- 省掉的整行计数主要落在 AIV Vec：−7.7 µs，与墙钟 −9.7 µs 同向。
- Fixpipe 没有变化，说明本轮只削选择阶段，没有改变 L0C→UB 交接。
- CANN 仍是低 Fixpipe、高 MTE1 的结构。

## 6. 判读

- 直方图配额确实省掉了一次整行扫描，方向有效；剩余差距仍在选择
  阶段（p88 AIV Vec 258.5 vs CANN 223.9 µs）和 Fixpipe
  （246.7 vs 120.4 µs）。
- 冷态 CANN 仍领先约 3.2%，按 README 不接入正式分发、不跑 P1–P8。
- 下一轮若继续，应优先压 Fixpipe 交接或选择阶段的剩余工作量；单纯
  再省一次扫描的空间已经不大。

## 7. 产物

- `runs/p88-develop/raw/`：`environment.log`、两版 ASC、
  `asc.sha256`、`sources.sha256`、`P3-lower.log`、`P3-a/b/c`、
  `cann-cold-probe.log`、edge/signed/bucket 日志、三组 PMU CSV 与
  `pmu-*.log`
- `runs/p88-develop/sources/`：`p88_hist_quota.py`
- `RESULT.md`、`summary.json`
