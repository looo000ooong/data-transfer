# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p10-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p9-develop/RESULT.md
- created_at: 2026-11-27T09:10:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

把算子从「score kernel」扩成「indexer 算子」：输出 `sparse_indices [m,topk] int32`
和 `sparse_values [m,topk] fp32`，与 CANN `lightning_indexer` 的对外契约对齐。

本节点只做**接口层**：topk 仍用 torch，先拿到完整契约、正确性基线和端到端成本。
不包含：自研 topk 内核、融合（不落 logits）、block_table/PA、mask_mode 3 的 cmp_residual_k。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 当前候选 C5 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 2 | 正确性参考 | runs/p1-baseline/reference.py |
| 3 | 性能分母 | runs/p5-baseline-cann/BASELINE.md |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | 新增 `indexer_fwd_v41_topk` | 输出 indices/values |
| 2 | 与 torch 参考 topk 对比 | indices 完全一致，values 同误差 |
| 3 | 12 case 端到端计时 | 得到 score+topk 的真实成本 |

## 权限与预算

卡 3；≤2 次编译；可修改 worktree 与 runs/p10-develop/**。
