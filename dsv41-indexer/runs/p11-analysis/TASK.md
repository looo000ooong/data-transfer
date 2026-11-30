# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p11-analysis
- node: analysis
- operation: collect-only
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/ascend-roofline/SKILL.md
- parent_run: runs/p10-develop/RESULT.md
- created_at: 2026-11-27T10:10:00+08:00
- performance_required: false
- diagnostics_required: true
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

用户问题：当前算子（C6 = score + topk）是否到达 roofline；没到就说明还有优化空间。

用 harness 的 `ascend-roofline` 对 score 与 topk 分别建条件 roofline，并用 p9 的 msprof
原始表核对 score 的实测 pipe 占用，给出每个 case 的 F/D/T、地板、MFU/BWU、限制资源和
剩余头寸。

完成条件：6 个 case 的 score roofline JSON + topk 带宽核算 + score 的 msprof pipe 汇总 +
结论与优化空间排序。
不包含：修改 kernel、重新验收精度/性能、与 CANN 做新对比。

## 输入

| 顺序 | 用途 | 路径 | 读取策略 |
| --- | --- | --- | --- |
| 1 | C6 实测时间 | runs/p10-develop/RESULT.md | snapshot |
| 2 | score msprof 原始表 | runs/p9-develop/prof17/ | snapshot |
| 3 | 峰值表 | .agents/skills/ascend-roofline/assets/peaks.json | snapshot |
| 4 | 计数规则 | .agents/skills/ascend-roofline/references/counts.md | snapshot |

## 权限与预算

只读源码与既有 prof；可写 runs/p11-analysis/**。不占卡。
