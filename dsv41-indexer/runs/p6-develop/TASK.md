# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p6-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p5-baseline-cann/RESULT.md
- created_at: 2026-11-26T11:55:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

落实 P3/P5 的结论：C2 在 prefill 落后 CANN 3.5-12x，主因是每行 query 一个 tile、K 每行重搬。本任务实现 block_Q 堆叠（block_Q 个 query 共享同一 K tile），完成全部必选精度与性能，对比 CANN 分母。
不包含：causal/K 块裁剪、mask 融合、b>1。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 新标杆 | runs/p5-baseline-cann/BASELINE.md |
| 2 | 当前候选 C2 | runs/p4-develop/CANDIDATE.md |
| 3 | 分析结论 | runs/p3-analysis/RESULT.md |
| 4 | 源码 | repos/operator/examples/indexer/indexer_fwd_v41.py |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | 诊断变体 C3 | 精度 + prefill 提升 |
| 2 | 全量 12 case | 精度 + 性能 |

## 权限与预算

卡 3；2 次编译 + 12 case；可修改 worktree 与 runs/p6-develop/**。
