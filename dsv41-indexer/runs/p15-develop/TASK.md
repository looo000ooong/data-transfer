# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p15-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p14-develop/RESULT.md
- created_at: 2026-11-28T11:00:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

单 kernel 融合第 1 步（go/no-go）：把 score 改成 **row-parallel**（每个 block 拥有整行组的
所有 N tile），为后续在 kernel 内做 running top-k 铺路。

- 对拍：row-parallel score 输出与 C8 逐元素一致。
- 计时：pre-1024-16k score ≤ **550 µs** 才继续融合；否则否决。
- 备份：C8 存于 runs/p14-develop/indexer_fwd_v41.C8.py（sha a98e9d56…）。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 现状 score | runs/p14-develop/indexer_fwd_v41.C8.py |
| 2 | 融合设计 | 见对话（row-parallel + running topk） |
| 3 | CANN 参考 | ops-transformer/.../arch35/ |

## 权限与预算

可写 runs/p15-develop/**。占卡 3。交付文件在门槛通过前不改。
