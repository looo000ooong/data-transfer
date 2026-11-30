# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p4-develop
- node: develop
- task: runs/p4-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-25T18:00:00+08:00
- analysis_data: runs/p4-develop/ANALYSIS_DATA.md
- accuracy_status: passed
- performance_status: passed
- regression_cause: none
- candidate_manifest: runs/p4-develop/CANDIDATE.md
- porting_evidence: runs/p2-port/PORTING.md
<!-- /harness-metadata -->

## 任务理解

落实 P3 方案：N-split 布局 + blk_n=512，完成全部必选精度与性能。

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | test_full_c2.log |
| 精度 | passed | 12/12，max_abs ≤ 6.1e-5 |
| mask | passed | mask_ok=True |
| 性能目标 | passed | 全部 ≥2.2x torch（decode 4.4-6.0x） |
| 采集完整性 | passed | 12/12 |

## 交付清单

| 产物 | 路径 |
| --- | --- |
| 源码 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 候选 | runs/p4-develop/CANDIDATE.md |
| 预检 | runs/p4-develop/PRECHECK.md |
| 分析数据 | runs/p4-develop/ANALYSIS_DATA.md |
| 日志 | runs/p4-develop/test_full_c2.log |

## 作业、资源与预算

none；1 次编译 + 12 case，卡 3。

## 下一步建议

可进入交付（P4 delivery）或继续可选优化（mask 融合、pipelining、block 数）。当前已达到“超过 torch 分母”的目标。
