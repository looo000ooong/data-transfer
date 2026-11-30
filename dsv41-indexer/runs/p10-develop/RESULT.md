# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p10-develop
- node: develop
- task: runs/p10-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-27T09:40:00+08:00
- accuracy_status: passed
- performance_status: not_run
- regression_cause: none
- candidate_manifest: runs/p10-develop/CANDIDATE.md
<!-- /harness-metadata -->

## 任务理解

只做接口层：新增 `indexer_fwd_v41_topk`，输出 `(indices [m,512] int32, values [m,512] fp32)`，
与 CANN `lightning_indexer` 的对外契约对齐。topk 仍用 torch。

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | 复用 C5 score kernel，无新增编译单元 |
| 精度 | passed | 自洽：与 `torch.topk(我们的 logits)` **逐元素完全一致**；与参考 logits 的 topk 相比索引差异 0.02–0.03%（边界并列），values 误差 ≤ 6.1e-5 |
| 性能目标 | not_run | 本节点不设目标（只建立基线） |
| 采集完整性 | not_applicable | 未采 msprof |

## 端到端成本（µs，卡 3）

| case | score | topk | 合计 | CANN（score+topk） | CANN/合计 |
| --- | --- | --- | --- | --- | --- |
| dec-512 | 17.2 | 19.9 | 37.1 | 36.3 | 0.98x |
| dec-64k | 20.9 | 27.5 | 48.5 | 54.0 | 1.11x |
| pre-16-4k | 20.6 | 22.7 | 43.2 | 47.7 | 1.10x |
| pre-128-8k | 56.1 | 29.5 | 85.6 | 74.9 | 0.88x |
| pre-512-16k | 285.1 | 278.3 | 563.5 | 280.8 | 0.50x |
| pre-1024-16k | 540.5 | 529.3 | 1069.8 | 517.9 | 0.48x |

**topk 单独占 44–50%**（大 prefill），和 score 同量级。

## 关键结论（决定下一步）

1. torch.topk 在 [1024,16384]→512 上要 **506–529 µs**（fp32）；bf16 只要 293 µs，但 logits 存 bf16
   会让 values 误差从 6e-5 涨到 ~0.5，精度不允许。
2. **把 topk 融进当前 score kernel 是净亏**：当前循环是「K tile 外层、query 组内层」，
   单个 block 看不到某一行在全部 K tile 上的结果；要融合就得改成「query 外层、K tile 内层」，
   K 会按行重搬（block_Q=2 时 K 流量 = (m/2)·n·d·2 = 2 GB），回到 C2 的 6.2 ms 量级。
3. CANN 能融合的原因只能是 **block_Q 很大**（K 每块只读一次）+ **每行 top-k 状态放 GM**
   （m×512×8B = 4 MB，每 K tile 读写一次 ≈ 128MB/32tile）。这需要重写主循环和 top-k 合并逻辑。
4. 因此「真正的 indexer 算子」有三条路，成本差异很大，需要用户定方向（见 STATE 的待决项）。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| `indexer_fwd_v41_topk` | repos/operator/examples/indexer/indexer_fwd_v41.py（文件末尾） |
| API 验证 | runs/p10-develop/test_topk_api.py、test_topk_api2.py |
| 候选清单 | runs/p10-develop/CANDIDATE.md |

## 作业、资源与预算

- 卡 3：计时与精度，已结束。未 commit。
