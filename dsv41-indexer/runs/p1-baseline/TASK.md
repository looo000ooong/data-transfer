# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p1-baseline
- node: establish-baseline
- operation: establish-and-measure
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-establish-baseline/SKILL.md
- parent_run: runs/p1-prepare/RESULT.md
- created_at: 2026-11-25T16:25:00+08:00
- performance_required: true
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

冻结 V4.1 indexer 的正确性参考、case、容限和计时协议，并测出 torch 参考在 162 卡 3 上的逐 case 耗时作为性能分母。完成条件：BASELINE.md ready、原始样本与脚本可复现。
不包含：TileLang 候选实现、kernel 优化。

## 输入与读取顺序

| 顺序 | 用途 | 路径 | snapshot/live | 身份 | 必需性 |
| --- | --- | --- | --- | --- | --- |
| 1 | 需求与 case | .workspace/dsv41-indexer/REQUIREMENTS.md | snapshot | r1+D7 | 必需 |
| 2 | 决定 | .workspace/dsv41-indexer/DECISIONS.md | live | D1-D7 | 必需 |
| 3 | 环境 | .workspace/dsv41-indexer/ENVIRONMENT.md | snapshot | r1 | 必需 |
| 4 | V4.1 参考语义 | /tmp/dsv41/model.py（Indexer.forward）、kernel.py（fp4_act_quant） | snapshot | HF 08c8657f | 必需 |

## 执行方式

| 步骤 | 位置 | 入口 | 预期输出 | 失败动作 |
| --- | --- | --- | --- | --- |
| 1 | 162 卡 3 | `reference.py` | 逐 case 参考输出与误差自检 | 记录缺口 |
| 2 | 162 卡 3 | `bench_torch.py` | 逐 case torch 耗时样本 | 记录缺口 |

## 权限、预算与归属

- 环境：ubuntu162-ascend950pr r1，卡 3
- 授权：用户 2026-11-25；DECISIONS D1-D7
- 预算：1 次参考运行 + 1 次计时（分钟级）
- 可修改：runs/p1-baseline/**
