# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p2-port
- node: port-baseline
- task: runs/p2-port/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-25T17:00:00+08:00
- analysis_data: runs/p2-port/ANALYSIS_DATA.md
- accuracy_status: passed
- performance_status: failed
- regression_cause: unknown
- candidate_manifest: runs/p2-port/CANDIDATE.md
- porting_evidence: runs/p2-port/PORTING.md
<!-- /harness-metadata -->

## 任务理解

把 3.2 npuir indexer 移植成 V4.1 bf16 版（main Ascend API），完成全部必选精度与逐 case 性能。

## 输入身份与变更

- BASELINE p1-baseline（ready）
- REQUIREMENTS r1+D7
- operator worktree base 562cbc7c

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | test_full.log |
| 精度 | passed | 12/12 case，max_abs ≤ 6.1e-5；mask 校验通过 |
| 性能目标 | failed | prefill ~0.53x torch；decode 1.6-8.7x |
| 采集完整性 | passed | 12/12 case 有样本 |

## 交付清单

| 产物 | 路径 |
| --- | --- |
| 源码 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 候选 | runs/p2-port/CANDIDATE.md |
| 移植说明 | runs/p2-port/PORTING.md |
| 预检 | runs/p2-port/PRECHECK.md |
| 分析数据 | runs/p2-port/ANALYSIS_DATA.md |
| 测试/日志 | runs/p2-port/test_full.py, test_full.log |

## 作业、资源与预算

none；1 次编译 + 12 case 计时，卡 3。

## 下一步建议

进入 harness-analysis：重点验证“q 每 tile 重载”假设，评估 q/w 复用、tile 顺序、pipelining 与 block 数。
