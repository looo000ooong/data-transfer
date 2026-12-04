# p78 轮次：PR33 同分块 FP8 vs BF16 最速验证

来源：`todo/p78/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` 指向 dev root），设备 4。原版代码固定为
PR33 `7fbf0b36403fc56eb9c1998a8e1fb278a1820bd7`。

构建记录（`raw/environment.log`）：

- TileLang：`/home/w00933195/tilelang/tilelang/__init__.py`，HEAD `f31c019d…`；
- 实际加载 `build/lib/libtilelang.so`，sha256 `4efe0a63…`；
- 设备：Ascend950PR_9579，28 AIC / 56 AIV，health OK；
- 形状：B=4、S=2048、C=2048、R=1、topk=512。

## 1. 结论先行

1. **两版精度均过**：FP8 与仅改 Q/K 存储类型的 BF16 都通过抽样检查
   （batch 0/3，row 0/511/512/1024/2047，短前缀、跨 512 边界、长行；
   索引合法且唯一，分数集合与 BF16 排名精确一致）。
2. **FP8 比 BF16 快 1.36×**：p50 145.25 vs 197.80 µs，p90 149.47 vs 198.47 µs。
3. **收益被 Fixpipe 吃掉**：Cube 90.61 vs 181.22 µs（2.0×），但 Fixpipe
   128.08 vs 199.56 µs，FP8 下仍占 task 88.7%，所以端到端只有 1.36×。
4. **ASC 与预验证一致**：FP8 `c97f6a0c…`、BF16 `01e5b345…`；MMAD 分别为
   `fp8_e4_t` / `bfloat16_t`，M256×N128×K128，Q 常驻 L0A，K 双缓冲 `&1`。
5. **本轮为诊断，不晋升**。PR33 只返回索引、按 BF16 排名，与我们的 FP32
   分数输出接口不同，成绩单列。当前最优仍为 `p70_p2_n256_stage3`。

## 2. 精度

- `P3-paired.log` 两行 `sampled_precision: pass`。
- 参考：CPU 上 `relu(q·k)` 按头乘权重求和，转 BF16 后取 top-k；
  与设备返回的索引分数集合逐元素相等（atol=0, rtol=0）。
- 覆盖：row 0（短前缀）、511/512（跨 512 边界）、1024、2047（长行），
  batch 0 与 batch 3。

## 3. 计时（µs，设备 4，交错 6 轮 × 10 次/样本）

| 变体 | p50 | p90 | 相对 BF16 |
|---|---:|---:|---:|
| FP8 | 145.25 | 149.47 | 0.734 |
| BF16 | 197.80 | 198.47 | 1.000 |

样本稳定：FP8 144.88–149.47，BF16 197.58–198.47。

## 4. PMU（P3，`main_kernel`）

| 变体 | task µs | Cube µs (占比) | Fixpipe µs (占比) | MTE2 µs (占比) | MTE1 µs | GM→L1 |
|---|---:|---:|---:|---:|---:|---:|
| FP8 | 148.49 | 90.61 (62.7%) | 128.08 (88.7%) | 138.33 (95.8%) | 20.23 | 5568 KB |
| BF16 | 204.08 | 181.22 (90.2%) | 199.56 (99.4%) | 190.44 (94.8%) | 37.05 | 11136 KB |

- FP8 让 Cube 与 MTE1 近似减半，GM→L1 流量从 11136 KB 降到 5568 KB。
- Fixpipe 从 199.56 只降到 128.08 µs，仍是 FP8 的绝对瓶颈：分数是 FP32，
  512 列输出与向量 epilogue 不随输入 dtype 缩小。
- 因此“FP8 输入 + Cube 类型”在这套分块下的实际上限约 1.36×，而不是 2×。

## 5. 生成代码

| 变体 | ASC 字节 | SHA256 |
|---|---:|---|
| FP8 | 126080 | `c97f6a0cbaa3c58da811fec62e108efeba1b7595c968200f37041154de1e10cb` |
| BF16 | 119776 | `01e5b3453123e1b879f48bd050b6eea44475bab697c39565f5dfff3016e1175f` |

- 两版 MMAD 均为 `256,128,128`，Q 常驻 L0A，`key_version_counter_1 & 1` 双缓冲。
- lowering 对 `prod` 与 `dots` 报非仿射缓冲版本告警，属预期，日志保留。

## 6. 判读

- PR33 的 FP8 路线在 Cube 上确实兑现了 2×，但该实现的端到端瓶颈已经转到
  Fixpipe/向量侧；若要把它搬回我们的平台，需要同时压缩分数搬运与 epilogue，
  否则只能拿到约 1.36×。
- 本轮未改我们的算子，也未跑 P1–P8；最优版本不变。

## 7. 产物

- `runs/p78-develop/raw/`：`environment.log`、`lower.log`、`P3-paired.log`、
  `run.log`、两版 ASC、两版 PMU 的 `OpBasicInfo.csv`/`PipeUtilization.csv`/
  `Memory.csv`、`fp8-pmu.log`、`bf16-pmu.log`
- `runs/p78-develop/sources/prefill_bf16.py`
- `RESULT.md`、`summary.json`
