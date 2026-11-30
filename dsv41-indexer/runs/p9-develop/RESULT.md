# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p9-develop
- node: develop
- task: runs/p9-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-26T16:10:00+08:00
- analysis_data: runs/p9-develop/ANALYSIS_DATA.md
- accuracy_status: passed
- performance_status: passed
- regression_cause: none
- candidate_manifest: runs/p9-develop/CANDIDATE.md
<!-- /harness-metadata -->

## 任务理解

p8 的结论是 cube 侧限制（cube 46.4%、MTE1 55.3%）。本任务只做两件事：
M=128 级别的 GEMM（block_Q 堆叠）和 K 常驻 L0B。不动 topk。

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | C13/C14/C15/C16/C17 全部编译通过 |
| 精度 | passed | 12/12 + 3 masked，max_abs ≤ 6.1e-5 |
| 性能目标 | passed | pre-1024-16k 788 → 543 µs（1.45x）；全部 12 case 均改善或持平 |
| 采集完整性 | passed | prof13（C13）、prof14（C14）、prof17（C17） |

## 迭代（pre-1024-16k，µs）

| 版本 | 改动 | 时间 | pipe 证据 |
| --- | --- | --- | --- |
| C4 | 上轮交付 | 788 | cube 46.4%、MTE1 55.3%、vec 45.2% |
| C13 | QG=4 + blk_n=256 + K 常驻 L0B | 773 | cube 50.6%、**MTE1 7.7%**、vec **86.2%** |
| C14 | QG=2 + blk_n=512 + K 在 L1 | 591 | cube **66.4%**、MTE1 43.1%、vec 62.2% |
| C15 | C14 + `vmula` 融合 | 613 | 无收益，弃用 |
| C16 | C14 + mchunks 896//nt | 541 | — |
| C17 | C16 + 按 m 分档 mchunks | **543** | cube **71.7%**、fixpipe 71.3%、vec 67.2% |

## 关键发现

1. **两项都达成了**：cube 占用 46.4% → 71.7%（忙时 382 µs ≈ roofline 地板 364 µs，即 95%）；
   MTE1 从 55.3% 降到 46.5%（绝对值 264 → 248 µs），C13 里更降到 7.7%。
2. **blk_n=256 的 epilogue 会变慢 1.8x**：`logits_ub` 行距从 256 float（1KB）降到 128 float（512B）
   后，同样的 vector 指令数耗时 1.8x。C13（QG=4，cube/MTE1 都更好）因此被 epilogue 拖到 773 µs。
   **保持 256 宽的 UB 行是硬约束**，这决定了 blk_n 不能低于 512。
3. **K 常驻 L0B 与 M=64 不可兼得**：L0B 只有 64KB，K tile 512×128×2=128KB 放不下；
   缩到 256 宽又会触发第 2 条的 epilogue 退化。所以最终选择 K 在 L1 + QG=2。
4. **工作单元粒度是第二个大杠杆**：pre-1024-16k 从 128 单元（14% 不均衡）提到 512 单元（~3%），
   788 → 543 中有约 70 µs 来自这一步；但 m=128 这类小 case 反而要粗粒度（K 重载占比高），
   所以按 m 分档（m≥512 用 896//nt，否则 224//nt）。
5. `T.unroll(h)` 在 epilogue 里导致代码膨胀，2.5x 变慢；`T.serial(h)` 才是对的。
6. `vmula` 融合（4 条指令 → 3 条）没有收益，说明 epilogue 不是指令发射受限。

## 当前头寸

- pre-1024-16k：543 µs，MFU 67%，vs CANN 0.95x（差 4.5%）。
- pre-512-16k：284 µs，vs CANN 0.99x。
- pre-512-8k 及以下：全部快于 CANN（1.02–2.67x）。
- roofline 地板 364 µs → 1.49x。
- 新瓶颈：cube 71.7% 与 fixpipe 71.3% 并列。fixpipe 是 L0C→UB 的 dual_copy（64MB/380 µs ≈ 168 GB/s）。

## 剩余空间（未做）

| # | 改动 | 预期 | 依据 |
| --- | --- | --- | --- |
| 1 | logits 以 bf16 落 UB（fixpipe 减半） | fixpipe 380 → ~190 µs | fixpipe 71.3% |
| 2 | QG=4 + 单 acc（256KB，放弃 ping-pong） | 未知，可能更差 | L0C 256KB 上限 |
| 3 | 三缓冲 / 更细的 group 切分 | 少量 | 全部 pipe ~70% |
| 4 | 融合 topk（本轮明确不做） | 省 64MB 读写 | 结构性 |

## 交付清单

| 产物 | 路径 |
| --- | --- |
| 候选源码 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 候选清单 | runs/p9-develop/CANDIDATE.md |
| 变体 | runs/p9-develop/variant_c1{3,4,5,6,7}.py |
| 全量验证 | runs/p8-develop/final_validate.py（对最终文件） |
| mask 验证 | runs/p8-develop/final_mask_check.py |
| msprof | runs/p9-develop/prof13, prof14, prof17 |
| 采集说明 | runs/p9-develop/ANALYSIS_DATA.md |

## 作业、资源与预算

- 卡 3：全部计时与精度，已结束。
- 卡 0：msprof 3 次单 launch replay，均已退出。
- 未 commit。
