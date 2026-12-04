# p78 RESULT

## 结论

- 在 950PR 上用 PR33 `7fbf0b3` 的同一套 M256×N128×K128 分块，P3 形状
  B4/S2048/C2048/topk512，原生 FP8 与仅改 Q/K 存储类型的 BF16 均**抽样精度通过**。
- 计时（同轮交错，p50）：FP8 **145.25 µs**，BF16 **197.80 µs**，
  FP8 快 **1.36×**（BF16/FP8 = 1.362）。
- PMU task duration：FP8 148.49 µs，BF16 204.08 µs。
- 收益来源明确：Cube 时间 181.22 → 90.61 µs（**2.0×**），但 Fixpipe
  （L0C→UB/向量）仍为 128.08 µs、占 task 88.7%，成为新瓶颈，所以端到端
  只有 1.36×，不是 2×。
- 两版 ASC sha256 与 README 预验证完全一致；MMAD 分别为 `fp8_e4_t` 与
  `bfloat16_t`，Q 常驻 L0A、K 双缓冲 `&1`。
- **本轮是诊断，不晋升任何候选。当前最优仍为 `p70_p2_n256_stage3`**
  （`runs/p71-develop/sources/p70_p2_n256_stage3.py`；新构建下 P3≈0.889、
  P2≈0.907）。PR33 接口只返回索引、按 BF16 排名，与我们的 FP32 分数输出
  不同，成绩单列。

## 计时（µs，设备 4，6 轮 × 10 次/样本）

| 变体 | p50 | p90 | 相对 |
|---|---:|---:|---:|
| FP8 | 145.25 | 149.47 | 1.00 |
| BF16 | 197.80 | 198.47 | 1.36 |

## PMU（P3，`main_kernel`，28 AIC / 56 AIV）

| 变体 | task µs | Cube µs (占比) | Fixpipe µs (占比) | MTE2 µs (占比) | MTE1 µs | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|
| FP8 | 148.49 | 90.61 (62.7%) | 128.08 (88.7%) | 138.33 (95.8%) | 20.23 | 5568 KB |
| BF16 | 204.08 | 181.22 (90.2%) | 199.56 (99.4%) | 190.44 (94.8%) | 37.05 | 11136 KB |

- FP8 把 Cube 与 MTE1 各减半（GM→L1 流量减半），但 Fixpipe 只从 199.56
  降到 128.08 µs，仍接近 task 时长，说明分数搬运/向量 epilogue 未随输入
  类型缩小。
- 这与我们 P3 的既有判断一致：Cube 不是唯一瓶颈，L0C→UB 与向量侧决定
  下限。

## 生成代码

| 变体 | ASC 字节 | SHA256 | MMAD 类型 |
|---|---:|---|---|
| FP8 | 126080 | `c97f6a0c…e10cb` | `fp8_e4_t` |
| BF16 | 119776 | `01e5b345…1175f` | `bfloat16_t` |

- 两版均为 M256×N128×K128，Q 常驻 L0A，K L0 双缓冲 `&1`。
- lowering 对 `prod`/`dots` 报非仿射缓冲版本告警，日志已保留。

## 证据

- `raw/environment.log`：PR33 pin、设备、TileLang dev root。
- `raw/P3-paired.log`：精度 pass 与两版计时样本。
- `raw/fp8-P3.asc`、`raw/bf16-P3.asc`。
- `raw/pmu-fp8/`、`raw/pmu-bf16/`：`OpBasicInfo.csv`、`PipeUtilization.csv`、
  `Memory.csv`。
- `raw/lower.log`、`raw/fp8-pmu.log`、`raw/bf16-pmu.log`、`raw/run.log`。
