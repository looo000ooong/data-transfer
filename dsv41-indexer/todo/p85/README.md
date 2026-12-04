# p85 · P3 加宽 FP32 Fixpipe 交接

p84 同卡两轮 p80 为 397.09/396.58 µs，CANN 为 362.65/364.17 µs。固定因果长度的 p79 还慢约 4 µs。按 28 个 AIC 的中位数，p80 与 CANN 的 Fixpipe 活跃时间为 230.31/120.53 µs，活跃带宽为 164.97/314.08 GB/s。Cube 时间接近。这些计数支持优先检查每次交接的宽度和效率，设备 profiler 的活跃时间不能当作墙钟节省量。

## 两个候选

| 变体 | BF16 MMAD | K L0B / FP32 L0C / AIV 接收槽 | 用途 |
|---|---|---|---|
| p80 | M256×N128×K128 | 2 / 2 / 2 | 当前 P3 |
| `n128_single` | M256×N128×K128 | 1 / 1 / 1 | 量化从双槽改单槽的代价 |
| `n256_single` | M256×N256×K128 | 1 / 1 / 1 | 加宽同一种 M-split Fixpipe 交接 |

两版都保留八条 query 共享 K、Q 常驻 L0A、K L1 双槽、实时长度、FP32 累加与精确选择。单个满长组的 FP32 Fixpipe 次数从 16 降为 8。按 P3 标准因果长度，预计整 shape 少约 47% 的交接，tile 取整会多搬约 5.9% 的 FP32 dot 字节。单槽会减少缓冲复用余量，需看墙钟与计数能否同时改善。N256 的 K L0B 和 FP32 L0C 各占 64 KiB、256 KiB，AIV 每侧接收槽为 128 KiB。候选只在生成模块的 P3 guard 生效。

## WSL 预验证

用 `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` dev build 导出三版 ASC，核对 Q 搬运、MMAD 尺寸、单 L0B/L0C 槽与原精度 FP32 M-split Fixpipe。p80 哈希与 p84 一致。候选哈希如下。

| 变体 | ASC SHA256 |
|---|---|
| `n128_single` | `ec6a32fb0391b66d58f9ab685b6791d3f24637f53617dc0b61d0b55778d9471a` |
| `n256_single` | `9d6caa2c0789861badfedb95f5ad16c14ac428c739acbc057291ca300ae609f4` |

## 工作机

固定同一张可跑 P3 的 950PR 和 CANN 9.2，从 `data-transfer` 根目录运行。若此前的 `507035` 再出现，保存报错设备和栈，换卡用新目录完成整组。

```bash
bash dsv41-indexer/todo/p85/run.sh /tmp/p85-p3 --pmu
```

- 先通过工作机 ASC 检查，再跑 p80、两个候选与 CANN 的两轮交错 p50/p90，保留原始样本。候选单独跑标准精度、实时长度原地更新、127/128/129 与 255/256/257 边界、负分数、并列分数及 FP32 近分。
- `--pmu` 只采 p80 和两条候选各一次 `msprof op` 的 `Memory,PipeUtilization` 汇总。回传两轮日志、精度、环境、候选源码及哈希、ASC、各 CSV 与 profiler 日志。对比 Fixpipe 活跃时长和带宽、Cube、AIV Vec、MTE1/MTE2 及 GM→L1，并确认命中的核。工作机无需采 PipeTimeline 或统计流水交集。
- 若 N128 单槽已有退化，用 N256 对 N128 的差异看加宽收益能补回多少。任何候选都要两轮精度通过，p50/p90 均低于 p80 和 CANN，才考虑把 P3 单独接入当前 p83/p82/p80 分发并跑全量 P1–P8。当前轮只上板 P3，晋升另行决定。
