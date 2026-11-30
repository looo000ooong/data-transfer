# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p14-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p13-analysis/RESULT.md
- created_at: 2026-11-28T09:30:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

落实 p13 方向 #1/#2（只改 topk，不动 score）：降低 topk 向量工作量与 GM 读遍数。
候选假设：
- H1：整行驻 UB（GM 只读一遍）→ 省 MTE2/未重叠。
- H2：直方图 256 元素/次（4×64 打包）→ 减少 chistv2 调用。

完成条件：每个假设实现 + 精度 + topk 单算子计时；无收益则记录并回退，给结论。

## 权限与预算

可写 runs/p14-develop/** 与 runs/p12-develop/topk_clean.py。占卡 3。
