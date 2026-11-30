# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p7-roofline
- node: analysis
- task: runs/p7-roofline/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-26T12:20:00+08:00
- analysis_data: runs/p7-roofline/ANALYSIS_DATA.md
- accuracy_status: not_applicable
- performance_status: not_run
- regression_cause: none
- candidate_manifest: runs/p4-develop/CANDIDATE.md
<!-- /harness-metadata -->

## 任务理解

不看 baseline，用 roofline + msprof 回答「C2 是否已到硬件瓶颈、还剩多少空间」。
只采集，不改 kernel，不重跑精度。

## 结论（一句话）

**没有到硬件瓶颈，差得很远。** 全量 C2 的 MFU 5.9%、BWU 2.8%；msprof 显示
AIV 的 vector pipe 占用 88.9%，但其中 **100% 是 SIMT VF（标量语义），真 vector
指令占用为 0%**；同时 Cube pipe 只有 12.1% 忙。瓶颈是 epilogue 的逐元素标量
归约，不是算力、也不是带宽。

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | not_applicable | 复用 p4 候选，本节点未改源码 |
| 精度 | not_applicable | 只采集 |
| 性能目标 | not_run | 本节点不设目标 |
| 采集完整性 | passed | 5 case roofline + 1 case msprof 全指标表 |

### 1. 条件 roofline（`calculate_roofline.py`，cube 峰值 378 TFLOPS / HBM 1.6 TB/s）

| case | m | n | 实测 T (µs) | useful TFLOPS | MFU | 时间地板 (µs) | 限制资源 | BWU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dec-64k | 1 | 65536 | 48.4 | 11.09 | 2.93% | 11.1 | HBM | 23.0% |
| pre-16-4k | 16 | 4096 | 46.7 | 11.50 | 3.04% | 1.4 | cube | 3.0% |
| pre-128-8k | 128 | 8192 | 407.5 | 21.08 | 5.58% | 22.7 | cube | 3.1% |
| pre-512-16k | 512 | 16384 | 3098.3 | 22.18 | 5.87% | 181.8 | cube | 2.9% |
| pre-1024-16k | 1024 | 16384 | 6199.4 | 22.17 | 5.87% | 363.6 | cube | 2.8% |

- F = 2·m·n·32·128；pre-1024-16k 为 137.44 GFLOP。
- 时间地板 = max(cube 364 µs, HBM 176 µs)；实测 6199 µs → **17x 理论头寸**。
- decode 是 HBM 限制（地板 11.1 µs，实测 48.4 µs，4.3x）；prefill 是 cube 限制
  （地板 364 µs，实测 6199 µs，17x）。两者都远未饱和。

### 2. msprof op 实测（pre-1024-16k，score kernel，Task 5208 µs，32 blocks / 28 AIC = 2 波）

AIC（Cube 核）：

| pipe | 占用 |
| --- | --- |
| cube | **12.1%** |
| mte2 (GM→L1) | 44.1% |
| mte1 (L1→L0) | 14.4% |
| fixpipe (L0C→UB) | 7.2% |
| scalar | 2.7% |

AIV（Vector 核，每 block 2643 µs）：

| pipe | 占用 |
| --- | --- |
| vector | **88.9%** |
| — 其中真 vector (vf) | **0.0%** |
| — 其中 SIMT VF | **88.9%** |
| scalar | 4.0% |
| mte2 | 8.7% |
| mte3 | 7.7% |

其他：AIC L2 读命中 99.76%；UB 读 36 GB/s、写 12.4 GB/s；AIC 主存读 25.5 GB/s。
msprof 自身结论：`latency bound: compute caused`、`aicore compute usage lower than 20%`、
`MTE1/MTE2/MTE3 bandwidth utilization lower than 80%`。

### 3. score / mask 拆分（卡 3，warmup 5 / rep 20 中位数）

| case | score only | full (score+mask) | mask |
| --- | --- | --- | --- |
| 1024×16384 | 5140.2 | 6214.7 | 1074.6 |
| 512×16384 | 2563.9 | 3099.5 | 535.6 |
| 1×65536 | 34.8 | 45.8 | 11.0 |

mask kernel 占 prefill 总时间 **17%**，而该 case 的 `compress_lens == n`，即
**没有任何元素需要写 -inf**，1075 µs 全是无效开销。

## 归因

1. **epilogue 是墙**：每 tile 对 (32, 256) 的 logits 做 `relu·w` 后按 head 求和，
   共 m·n·h = 536.9M 次标量运算。`T.SimtVF(threads=256)` 编译成 SIMT VF（一线程
   一元素），实测 2340 µs → 229 Melem/s；而 56 AIV × 128 lane × 1.65 GHz ≈
   11.8 Gelem/s，即当前只用到 **约 2% 的 vector 吞吐**。
2. **Cube 被饿着**：cube 只忙 12.1%，因为每个 tile 的 GEMM（32×512×128）之后必须
   等 AIV 把 epilogue 做完才能进下一个 tile；AIC/AIV 没有跨 tile 流水。
3. **MTE2 是第二瓶颈**：44.1%，来自每个 query tile 重搬 128 KB 的 K；L2 命中
   99.76%，所以不是 HBM 问题，而是搬运算力。
4. **mask kernel 是纯浪费**：逐元素 `idx//n`、`idx%n` 做边界判断，15.6 Gelem/s；
   按行写连续区间即可，且 `cl==n` 时应直接跳过。

## 优化空间（按性价比排序）

| # | 改动 | 预计收益 | 依据 |
| --- | --- | --- | --- |
| 1 | epilogue 改 `T.SimdVF` + `T.simd.vrelu/vmul`，按 head 做 256 lane 向量 FMA | epilogue 2340 µs → ~180 µs（13x） | vf_ratio=0，SIMT VF 88.9% |
| 2 | mask 改按行写连续区间 + `cl>=n` 早退 | 1075 µs → ~0–80 µs | 该 case 无元素需 mask |
| 3 | 每 K tile 服务多个 query 行（C3 思路），降 MTE2 | 1197 µs → ~150 µs | mte2 44.1%，L2 命中 99.8% |
| 4 | AIC/AIV 跨 tile 流水（双缓冲 acc） | 隐藏 cube 与 vector 串行 | cube 12% vs vector 89% |

1+2 后 prefill 1024×16384 预计 **~1.3 ms**（4.8x）；再加 3 预计 **~0.6 ms**。
decode 已接近 HBM 地板（4.3x），收益主要来自 1 和 2。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| roofline 输入/输出 | runs/p7-roofline/{dec-64k,pre-16-4k,pre-128-8k,pre-512-16k,pre-1024-16k}.json + gen_specs.py |
| msprof 原始表 | runs/p7-roofline/prof/OPPROF_20261126120430_AOMWKRDPUPZPMIPT/ |
| msprof worker | runs/p7-roofline/worker.py |
| score/mask 拆分 | runs/p7-roofline/split_time.py |
| 采集说明 | runs/p7-roofline/ANALYSIS_DATA.md |

## 作业、资源与预算

- 卡 3：split_time.py，已完成，无残留。
- 卡 0：msprof op 单次 replay，已完成，进程退出；输出目录已保留。
- 未修改源码；worktree 仍为 C2。
