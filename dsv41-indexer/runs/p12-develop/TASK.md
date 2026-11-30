# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p12-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p11-analysis/RESULT.md
- created_at: 2026-11-27T16:30:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

落实 p11-analysis 剩余头寸 #1：**自研 topk kernel 替换 torch.topk**，作为完整
indexer 算子（score + topk）的一部分交付到 `repos/operator/examples/indexer/indexer_fwd_v41.py`。

- 输出顺序：**升序 index**，对齐 CANN `lightning_indexer` 的 sparse_indices。
- 精度：与 torch.topk 在值层面一致（集合相同、值误差 0）；并列值允许索引置换。
- 性能：对 CANN `lightning_indexer`（score+topk 融合）端到端计时，12 个 case。

完成条件：kernel 集成进交付文件、精度对拍通过、12 case 对 CANN 端到端数字。
不包含：融合重构（路线 C）、修改 score kernel。

## 输入

| 顺序 | 用途 | 路径 | 读取策略 |
| --- | --- | --- | --- |
| 1 | 剩余头寸与依据 | runs/p11-analysis/RESULT.md | snapshot |
| 2 | 正确 baseline 调用与数字 | runs/p5-baseline-cann/BASELINE.md | snapshot |
| 3 | 当前 score kernel | repos/operator/examples/indexer/indexer_fwd_v41.py | snapshot |
| 4 | torch.topk 参考 | repos/operator/examples/indexer/reference.py | snapshot |

## 权限与预算

可写 runs/p12-develop/** 与交付文件 indexer_fwd_v41.py。占卡 3。
