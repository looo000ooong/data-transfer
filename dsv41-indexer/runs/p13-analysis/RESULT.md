# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p13-analysis
- node: analysis
- task: runs/p13-analysis/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T10:20:00+08:00
- accuracy_status: not_applicable
- performance_status: not_run
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 结论

大 shape 劣化的根因**不是 score，而是 topk 的算法与数据流**；而且 score 本身也已略慢于
CANN 的整个融合算子。

### 差距分解（pre-1024-16k，µs）

| 项 | 我们 | CANN | 差 |
| --- | --- | --- | --- |
| score | 540.5 | (含在 517 内) | score 单项已 > CANN 全算子 |
| topk | 350.7 | (含在 517 内) | |
| 端到端 | 916.4 | 516.7 | 1.77x |

小 shape 不劣化是因为 n 小：我们 topk 的 3 遍全量扫描成本 ∝ n，n 小时被 score/启动开销掩盖；
n 大时 topk 线性放大成为主项。

## CANN `lightning_indexer` 的做法（arch35）

1. **单 kernel 三阶段流水**：Cube 算 q·k → Vector1 做 relu·w 归约出 score（写 GM workspace）
   → Topk Vector 读回 score 做选择。Cube 与 Vector 用 `CrossCoreSetFlag/WaitFlag` 跨核重叠。
2. **基数选择（radix select），不是浮点直方图**：
   - 先把 float score 转成**可排序 uint32 键**：`bits=reinterpret_u32(x)`；
     `mask = (bits>>31)? 0xFFFFFFFF : 0x80000000`；`key = bits ^ mask`（单调）。
   - 对键的 4 个字节做 4 级 8-bit 基数选择，每级 256 bin（两次 128-bin `Histograms`，
     BIN0/BIN1）。每级用 `FindTargetBinAndUpdateNextK` 求目标 bin 并更新 next-k。
   - 无 max pass、无浮点 scale、无浮点比较；比较都是整数。
3. **trunk 流式 + running top-k**：按 trunk（8192，topk 大时 4096/1024）从 GM 读一次 score，
   与上一轮 top-k 合并成 (k+trunk) 缓冲再做 radix；每元素只从 GM 读**一遍**。
4. **256 元素/批**：用 `DeInterleave` 一次拆 4 个字节平面，单次 `Histograms` 处理 256 个元素
   （我们目前 64 个/次）。
5. score 也是经 GM workspace 交接，**不是纯 UB 融合**——所以 CANN 的优势主要是：
   单次启动 + cube/vector 重叠 + topk 只读一遍 GM + radix 整数运算。

## 我们的做法（C7）

- 独立 topk kernel：pass1 max（读 n）→ pass2 浮点直方图 128 bin（读 n）→ pass3 压缩候选
  （读 n，2 次 `vscatter`）→ 3 级浮点细化 → 两遍输出压缩。
- **3 遍全量 GM 读**（192MB @ pre-1024-16k）+ 浮点缩放/转换 + 2 次 scatter/元素。
- msprof：vec 75.6%、MTE2 19.6%，load-use 冲突 49%——向量受限但含大量可省的浮点工作。

## 优化方向（按性价比）

| # | 改动 | 预期 | 依据 |
| --- | --- | --- | --- |
| 1 | topk 改 **radix select on uint32 键**，整行驻 UB（n≤32K），无 max/无浮点 | topk 350→~120-180 | CANN 同款；省 1 遍 GM + 全部浮点转换 |
| 2 | topk 读 GM 从 3 遍降到 1 遍（整行驻 UB / trunk running topk） | 省 ~87 µs GM | 192MB→64MB |
| 3 | score 与 topk 融合 / 重叠（cube-vector 流水） | score+topk 接近 max(540,topk) | CANN 单 kernel |
| 4 | score fixpipe/占空比（p11 #2/#3） | score 540→~450 | p11 roofline |

**本阶段先做 #1+#2（只改 topk，不动 score kernel）**：radix select + 整行驻 UB，
一次 GM 读。目标 topk ~150 µs，端到端 pre-1024-16k ~700 µs（0.74x CANN）。
#3 需动 score kernel，另开任务并先确认范围。

## Roofline：大 shape 是否有硬件打满

结论：**没有任何硬件单元在墙钟层面被打满。** Cube 只在“忙时”打满峰值，但整体占空比
只有 64–67%；topk 的 vector 75.7%、MTE2 19.7%、HBM 34%。所以仍有优化空间。

### score（pre-1024-16k，msprof + 峰值表）

| 单元 | 实测 | 峰值/地板 | 利用率 | 判定 |
| --- | --- | --- | --- | --- |
| Cube（忙时） | 363.1 µs | 363.6 µs @ 378 TFLOPS bf16 | **100.1%** | 忙时已到峰值，无法更快 |
| Cube（墙钟占空） | 363.1/540.5 | — | 67.2% | **空转 33%，等 fixpipe/epilogue** |
| Fixpipe | 360.9 µs | pipe busy | 66.8% | 并列瓶颈 |
| HBM | 77.3 MB/540.5 µs = 143 GB/s | 1600 GB/s | 8.9% | 不瓶颈 |

→ score 的 Cube 吞吐已到顶，但**墙钟只用了 67%**；头寸在 cube/fixpipe 重叠（540→~364，1.49x）。

### topk（pre-1024-16k）

| 单元 | 实测 | 利用率 | 判定 |
| --- | --- | --- | --- |
| Vector | 277.2/366.3 µs | 75.7% | 有 24% 空转；且向量工作量本身可减（浮点转换/3 遍/scatter） |
| MTE2 | 72.0/366.3 µs | 19.7% | 不瓶颈 |
| HBM | 192 MB/350.7 µs = 547 GB/s | 34.2% | 不瓶颈 |

→ topk 没有任何单元打满，**优化空间在算法（radix、少遍数）而非硬件上限**。

### 各 case score Cube 墙钟 MFU（ops/378 TFLOPS / 实测）

dec-512 0.06%、dec-64k 6.8%、pre-16-4k 6.9%、pre-128-8k 40.5%、pre-512-16k 63.8%、
pre-1024-16k 67.3%。大 shape 的 Cube 忙时≈地板，差在占空比。

数据：`runs/p13-analysis/roofline_units.csv`。
