# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p13-analysis
- node: analysis
- operation: collect-only
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-analysis/SKILL.md
- parent_run: runs/p12-develop/RESULT.md
- created_at: 2026-11-28T10:00:00+08:00
- performance_required: false
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

用户问题：小 shape 性能可以，为什么大 shape 劣化这么多？参考 ops-transformer 的 CANN
`lightning_indexer` 实现，分析差距在哪，据此定优化方向。

完成条件：CANN 算法与结构分析 + 差距分解（score / topk 各自）+ 按差距排序的优化方向。
不包含：改 kernel（下一 develop 节点做）。

## 输入

| 顺序 | 用途 | 路径 | 读取策略 |
| --- | --- | --- | --- |
| 1 | 我们 C7 实测 | runs/p12-develop/RESULT.md | snapshot |
| 2 | CANN 基线 | runs/p5-baseline-cann/BASELINE.md | snapshot |
| 3 | CANN kernel 源码 | /home/w00933195/ops-transformer/attention/lightning_indexer_v2/op_kernel/arch35/ | snapshot |
| 4 | roofline | runs/p11-analysis/RESULT.md | snapshot |

## 权限与预算

只读源码与既有记录；可写 runs/p13-analysis/**。不占卡。
