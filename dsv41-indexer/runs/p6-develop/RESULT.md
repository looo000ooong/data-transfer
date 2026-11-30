# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p6-develop
- node: develop
- task: runs/p6-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-26T12:00:00+08:00
- analysis_data: runs/p6-develop/test_c3.log; runs/p6-develop/test_full_c3.log
- accuracy_status: passed
- performance_status: failed
- regression_cause: idea
- candidate_manifest: runs/p6-develop/CANDIDATE_C3.md
- porting_evidence: runs/p2-port/PORTING.md
<!-- /harness-metadata -->

## 任务理解

按 P5 结论实现 block_Q 堆叠（多个 query 共享 K tile），目标缩小 prefill 与 CANN 的差距。

## 结果

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 精度 | passed | 12/12，max_abs ≤ 6.1e-5；mask 通过 |
| 性能 | failed（未改进） | C3 与 C2 持平：pre-512-16k 3142 vs 3100 µs；pre-1024-16k 6264 vs 6199 µs |
| 结论 | C3 不采纳 | 恢复 C2 为最佳候选 |

## 关键发现

- block_Q 堆叠（K 复用）**没有收益**，与 P3 的“q 重载不是瓶颈”一致。
- 剩余差距是结构性的：
  1. C2/C3 都把完整 `[m,n]` logits 写到 GM（pre-1024-16k 为 64MB），再做独立 mask 和 torch topk；CANN 融合 score+topk，只写 `m*512` 个结果。
  2. 因此 C2 的有效算力约 22 TFLOPS，CANN 约 265 TFLOPS（按同一 FLOP 计）。
- 继续做 tile/pipeline 微调无法弥补这个量级；需要“融合 topk、不落全量 logits”的重构。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| C3 源码 | runs/p6-develop/variant_c3.py（未采纳） |
| C3 全量日志 | test_full_c3.log |
| 结论 | 本文件 |

## 下一步建议

两条路，需用户选择：
1. **融合 topk**：在 score 的 tile 循环里维护每行 top-k，避免写全量 logits；工作量大，但这是追上 CANN 的唯一路径。
2. **接受现状**：保留 C2，作为“正确、decode 同档、prefill 慢”的交付。
