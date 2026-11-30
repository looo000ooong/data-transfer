# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p7-roofline
- node: analysis
- operation: collect-only
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/ascend-roofline/SKILL.md
- parent_run: runs/p6-develop/RESULT.md
- created_at: 2026-11-26T12:00:00+08:00
- performance_required: false
- diagnostics_required: true
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

用户问题：不看 baseline，当前 C2 实现有没有到硬件瓶颈、还有多少优化空间。
本任务用 harness 的 `ascend-roofline`（MFU/BWU/条件 roofline）和 `msprof op`
（Cube/Vector/MTE 实测占用）回答该问题，交付可复算的 F/D/T、峰值、MFU/BWU、
实测 pipe 占用和瓶颈归因。

完成条件：5 个代表 case 的 roofline JSON + 1 个 prefill 代表 case 的 msprof
原始表 + 结论与下一步实验清单。
不包含：修改 kernel、重新验收精度/性能、与 CANN 比较。

## 输入

| 顺序 | 用途 | 路径 | 读取策略 |
| --- | --- | --- | --- |
| 1 | 冻结性能样本 | runs/p5-baseline-cann/BASELINE.md | snapshot |
| 2 | 当前候选源码 | repos/operator/examples/indexer/indexer_fwd_v41.py | live |
| 3 | roofline 峰值表 | .agents/skills/ascend-roofline/assets/peaks.json | snapshot |
| 4 | 采集方法 | .agents/skills/harness-develop/references/onboard-diagnostics.md | snapshot |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | `calculate_mfu.py`（catalog 950pr/28/28/bf16） | 逐 case MFU |
| 2 | `calculate_roofline.py`（JSON，HBM 1.6 TB/s，cube 峰值） | 条件 roofline 与 BWU |
| 3 | `msprof op --aic-metrics=ArithmeticUtilization,PipeUtilization,Memory,Occupancy,Roofline` | 实测 pipe 占用 |
| 4 | score/mask 拆分计时 | 两段各占多少 |

## 权限与预算

卡 3（msprof 用卡 0，单次 replay）；只读源码，可写 runs/p7-roofline/**。
