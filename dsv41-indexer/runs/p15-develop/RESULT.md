# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p15-develop
- node: develop
- task: runs/p15-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T11:40:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 结论

**第 1 步（row-parallel score-only）正确但慢 ~9%，处于 go/no-go 门槛边缘（559 vs 550）。**
qg=2/s2=512 是最优 row-parallel 配置；qg=4/s2=256 严重退化（838）。交付文件未改，仍为 C8。

## 实测（score-only，µs，卡 3）

| 配置 | pre-1024-16k | pre-512-16k | pre-128-8k | 精度 |
| --- | --- | --- | --- | --- |
| C8（N-split，交付） | 513.0 | 284.8 | 56.5 | — |
| row-parallel qg=2/s2=512 | **559.4** | 326.7 | 76.1 | maxdiff 0 |
| row-parallel qg=4/s2=256 | 838.0 | 444.6 | 124.2 | maxdiff 0 |

## 归因

- row-parallel 下 k tile 每 block 每 N tile 重载一次：28 次/tile vs C8 的 16 次/tile
  → k 读 112MB vs 64MB（+30 µs），加上 q 重载/流水差异，合计 +46 µs。
- 这是 row-parallel 的固有代价（CANN 也接受，它靠重叠摊掉）。
- qg=4 想用 M=128 填满 Cube，但 s2 被迫降到 256，GEMM N 变小反而更差。

## 判定与建议

- 门槛 ≤550 未严格通过（559，超 1.6%）。
- 但融合的潜在收益（省掉独立 topk 的 ~350 µs）远大于 46 µs 的 GEMM 代价，
  **前提是 topk 能与 cube 重叠**（这是第 2/3 步的核心风险）。
- 建议：继续第 2 步（在 row-parallel 上加 running topk），但这是大改动、重叠不确定。
  若第 3 步重叠不成立，回退 C8。

## 备份

C8：runs/p14-develop/indexer_fwd_v41.C8.py（sha a98e9d56…）。
