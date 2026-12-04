# P3 补充分析：Roofline / MFU / BWU

对象：当前最优 P3 算子 `runs/p80-develop/sources/p80_live_qresident.py`。
数据：p87 轮同轮 PMU（设备 5，`main_kernel`，28 AIC / 56 AIV），
task 402.61 µs，wall p50 395.84 µs。p87 的 `p87_bucket32` 未晋升，
本分析不改变当前最优。

## 1. 口径

P3：B=4、S=2048、L=2048、r=1、H=32、D=128、topk=512，因果可见
`c=i+1`。

- 有用计算量：
  `2·H·D·B·Σ(i+1) = 2×32×128×4×2,098,176 = 68.75 GFLOP`
- 峰值：Cube bf16 378 TFLOPS，Vector fp32 23 TFLOPS，
  HBM 1.6 TB/s（950PR 9579，28/56，1650 MHz；白皮书表 3-1 / 表 4-2）。

## 2. MFU（Cube）

| 分母 | MFU | 实际算力 |
|---|---:|---:|
| wall 402.61 µs | **45.2%** | 170.8 TFLOPS |
| Cube active 192.89 µs | **94.3%** | 356.4 TFLOPS |

Cube 激活时接近打满；剩余约 6% 是 N=128 分块对因果边界的 padding。
但 Cube 只占 wall 的 47.9%，一半以上时间不在算。

复算：

```bash
python3 calculate_mfu.py --engine cube --device 950pr --device-cores 28 \
  --cores 28 --dtype bf16 --m 2048 --n 2048 --k 128 --batch 128 \
  --mask causal --time 402.607 --unit us --iterations 1
```

## 3. BWU（HBM）

PMU 主存流量：读 353.7 MB + 写 33.5 MB = **386.7 MB**
（写含 topk 索引/值 33.5 MB）。

- `386.7 MB / 402.61 µs = 960 GB/s` → **BWU = 60.0%**（1.6 TB/s）
- MTE2 active 时 GM→L1 约 1.5 TB/s（≈94% 峰值），但 MTE2 只占 wall
  的 53.6%。

复算：

```bash
python3 calculate_bwu.py --csv pmu-p80/Memory.csv <rows> \
  --column "read_main_memory_datas(KB)" \
  --column "write_main_memory_datas(KB)" \
  --amount-unit KiB --resource HBM --direction read+write \
  --time-us 402.607 --time-scope task \
  --peak-gbps 1600 --peak-source "950PR product HBM 1.6 TB/s"
```

## 4. 算术强度与屋顶

- AI = 68.75 GFLOP / 386.7 MB = **177.8 FLOP/B**
- 机器平衡点 = 378 / 1.6 = **236 FLOP/B**
- AI 低于平衡点：HBM 屋顶约 242 µs，Cube 屋顶约 182 µs
- 实际 403 µs ≈ 最高屋顶的 **60%**，两个屋顶都没打到

## 5. 各流水占比（wall 402.6 µs）

| 资源 | 时间 | 占 wall |
|---|---:|---:|
| AIV Vec | 290.2 µs | **72%** |
| Fixpipe (L0C→UB) | 232.2 µs | 58% |
| MTE2 | 215.8 µs | 54% |
| Cube | 192.9 µs | 48% |
| AIV task | ~399.8 µs | ≈100% |

## 6. 判定

**不是 Cube 计算瓶颈，也不是 HBM 带宽瓶颈，而是 GEMM 之后的片上
搬运/选择流水瓶颈。**

1. Cube MFU 激活时 94.3%，但 duty 只有 48%；HBM BWU 只有 60%。
2. wall ≈ AIV task（399.8 µs），AIV Vec 290 µs 是最大单项；而 AIV 的
   FP32 有效运算只有约 0.8 GFLOP，按 23 TFLOPS 算 MFU < 0.2% ——
   这 290 µs 几乎全是选择/搬运，不是向量算术。
3. Fixpipe 搬 FP32 分数约 `284.8M×4 B = 1.14 GB`，232.2 µs →
   **4.9 TB/s**（175 GB/s/core）；CANN 同样数据 120.4 µs →
   **9.5 TB/s**（338 GB/s/core）。我们的 L0C→UB 交接只有 CANN 的
   约 **52%** 速率。
4. p87 把 AIV Vec 从 290→266 µs，墙钟只降 11.5 µs，同时 Fixpipe
   232→247 µs，说明两者在争同一条后处理路径。

下一步应继续压 **Fixpipe 字节数/交接速率 + AIV 选择工作量**，
而不是再调 Cube 分块或 K 预取；HBM 还有 40% 余量，Cube 分块也不是
当前限制项。

## 7. 口径说明

- MFU 用 wall 与 Cube active 两个分母分列；单看 45.2% 会低估 Cube
  效率，单看 94.3% 会掩盖 52% 的空转。
- Fixpipe 字节是按“Cube 执行 FLOPs ÷ (2·K) × 4 B”推导的 FP32 分数
  量，PMU 没有 L0C→UB 的直接字节计数器；CANN 用同一公式对比。
- HBM 读包含 AIC 与 AIV 两侧的 `read_main_memory_datas`；因此不能把
  它直接除以 AIC MTE2 active 时间（会超过 100%），本报告只用 task
  时间口径。
- CSV 的 `KB` 按 1024 B（KiB）解释；与 `GM_to_L1_datas` 的块级数值
  一致。
- PMU task（402.61 µs）比 wall p50（395.84 µs）略高，属于 profiler
  开销/时钟状态差异；本报告的分母与计数器同源。
