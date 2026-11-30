# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p3-analysis
- node: analysis
- operation: diagnose
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-analysis/SKILL.md
- parent_run: runs/p2-port/RESULT.md
- created_at: 2026-11-25T17:10:00+08:00
- performance_required: false
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

针对 C1 的 prefill ~0.53x 差距，验证“q/w 每 n-tile 重载”假设，给出有优先级的修改方案和验证计划。
不包含：正式候选实现（交给 develop）。

## 输入

| 顺序 | 用途 | 路径 | 策略 |
| --- | --- | --- | --- |
| 1 | 候选 | runs/p2-port/CANDIDATE.md | snapshot |
| 2 | 分析数据 | runs/p2-port/ANALYSIS_DATA.md | snapshot |
| 3 | 标杆 | runs/p1-baseline/BASELINE.md | snapshot |
| 4 | 源码 | repos/operator/examples/indexer/indexer_fwd_v41.py | snapshot |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | 诊断变体 C2（q/w 提到 m 循环外） | prefill 是否显著改善 |
| 2 | 对比 decode/prefill | 确认 trade-off |

## 权限与预算

- 卡 3，1 次编译 + 12 case；可修改 runs/p3-analysis/**
