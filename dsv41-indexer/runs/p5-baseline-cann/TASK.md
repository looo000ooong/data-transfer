# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p5-baseline-cann
- node: establish-baseline
- operation: update-baseline
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-establish-baseline/SKILL.md
- parent_run: runs/p4-develop/RESULT.md
- created_at: 2026-11-26T11:40:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

按用户 2026-11-26 要求，把性能分母从 torch 换成 `/home/w00933195/ops-transformer` 的 `lightning_indexer`（顶层 attention/lightning_indexer_v2，支持 Ascend 950）。torch 仅保留为正确性参考。
不包含：优化 C2。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 旧标杆 | runs/p1-baseline/BASELINE.md |
| 2 | 候选 | runs/p4-develop/CANDIDATE.md |
| 3 | CANN 算子 | /home/w00933195/ops-transformer/attention/lightning_indexer_v2 |
| 4 | 环境 | ENVIRONMENT.md r1 |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | `probe_cann.py` | 950 上跑通 |
| 2 | `bench_cann.py` | 12 case 的 CANN/C2 计时 |

## 权限与预算

卡 3；1 次 JIT 构建（已完成）+ 12 case 计时。
