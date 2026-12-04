# p85 RESULT

## 结论

- 两个候选都能通过精度，但**单槽代价远大于 Fixpipe 收益**：
  - `n128_single`：490.63 / 489.58 µs，比 p80 慢 **+23.6% / +23.7%**。
  - `n256_single`：727.23 / 726.44 µs，比 p80 慢 **+83.3% / +83.6%**。
- **N256 加宽确实压低了 Fixpipe**：233.24 → 136.52 µs，MTE2 220.28 →
  180.79 µs；但单槽失去双缓冲重叠，task 反而涨到 725.7 µs。
- **N128 单槽的管道忙时几乎没变**（Cube 193.6、Fixpipe 247.4、MTE2
  250.4），task 却 +88 µs，说明主要损失是流水停顿，不是某条管道变慢。
- **本轮 CANN 为 397.43 / 403.38 µs**，p80 为 396.83 / 395.72 µs，
  CANN/ours = 1.001 / 1.019，即本轮基本持平。p84 的 CANN 362–364 µs
  应是不同的时钟/设备状态，P3 的“9% 差距”不是稳定量。
- **不晋升**：单槽加宽路线不可行；要压 Fixpipe 必须保留双缓冲，从交接
  字节数/布局入手（例如先打包成更窄的键），而不是改槽数或加宽 N。

## 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a（设备 4） | 轮 b（设备 7） | 相对 p80 |
|---|---:|---:|---:|
| `p80` | 396.83 | 395.72 | 1.000 |
| `n128_single` | 490.63 | 489.58 | +23.6% |
| `n256_single` | 727.23 | 726.44 | +83.5% |
| CANN | 397.43 | 403.38 | — |

- CANN/ours（p80）：1.001 / 1.019，本轮持平。
- 轮 b 因设备 4/5 的 507035 换到设备 7 完成。

## 精度

- `p80`：correctness pass。
- `n128_single` / `n256_single`：
  - `initial`、`in_place_update` pass；
  - 边界 0/127/128/129/255/256/257 pass；
  - 有符号、全零、近并列 pass。

## PMU（`main_kernel`，28 AIC / 56 AIV）

| 变体 | task µs | Cube (占比) | Fixpipe (占比) | MTE1 | MTE2 (占比) | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|
| `p80` | 403.64 | 193.63 (48.7%) | 233.24 (58.6%) | 41.29 | 220.28 (55.4%) | 12357 KB |
| `n128_single` | 491.82 | 193.63 (39.8%) | 247.43 (50.8%) | 39.44 | 250.38 (51.4%) | 12357 KB |
| `n256_single` | 725.71 | 204.80 (28.4%) | **136.52 (18.9%)** | 36.30 | **180.79 (25.1%)** | 12933 KB |

- N256 的 Fixpipe/MTE2 明显下降，但 task 反而最高，说明单槽串行化造成的
  空闲/停顿占主导。
- N128 单槽的管道时间与 p80 接近，task 却 +88 µs，同样是停顿。
- 单槽让 Cube 与 Fixpipe 无法重叠，收益被完全吃掉。

## 生成代码

| 变体 | ASC SHA256 |
|---|---|
| `p80` | `9a6dc48e…d74bdb` |
| `n128_single` | `ec6a32fb…78d9471a` |
| `n256_single` | `9d6caa2c…0ae609f4` |

- 与 README 预验证一致；三版均为 Q 常驻 L0A、BF16 MMAD、FP32 M-split
  Fixpipe；候选把 K L0B / FP32 L0C / AIV 接收槽改为 1 槽。
- N256 的 K L0B 与 FP32 L0C 各 64 KiB / 256 KiB，AIV 每侧 128 KiB。

## 当前最优

- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余：`p80_live_qresident.py`
- 本轮不晋升。

## 证据

- `raw/environment.log`、`raw/run.log`
- `raw/P3-p80.asc`、`raw/P3-n128_single.asc`、`raw/P3-n256_single.asc`、
  `raw/asc.sha256`、`raw/sources.sha256`、`raw/P3-lower.log`
- `raw/P3-a.log`、`raw/P3-b.log`
- `raw/*-edge.log`、`raw/*-signed.log`
- `raw/pmu-p80/`、`raw/pmu-n128_single/`、`raw/pmu-n256_single/` 的
  `OpBasicInfo.csv`、`PipeUtilization.csv`、`Memory.csv` 与 `pmu-*.log`
- `sources/n128_single.py`、`sources/n256_single.py`
