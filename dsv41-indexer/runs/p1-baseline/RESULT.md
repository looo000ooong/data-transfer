# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p1-baseline
- node: establish-baseline
- task: runs/p1-baseline/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-25T16:35:00+08:00
- analysis_data: not_applicable（标杆节点）
- accuracy_status: not_applicable
- performance_status: not_applicable
- regression_cause: none
- candidate_manifest: not_applicable
- porting_evidence: not_applicable
<!-- /harness-metadata -->

## 任务理解

冻结 V4.1 indexer 的 torch 参考、case、容限、计时协议，并测出分母。

## 输入身份与变更

- REQUIREMENTS r1 + D7 扩展 case
- DECISIONS D1-D7
- ENVIRONMENT r1
- V4.1 参考源码：HF 08c8657f

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | not_applicable | 纯 torch 参考 |
| 精度 | not_applicable | 参考自身，无候选 |
| 性能目标 | not_applicable | 本节点只建立分母 |
| 采集完整性 | passed | 12/12 case 有样本 |

## 交付清单

| 产物 | 路径 | 用途 |
| --- | --- | --- |
| BASELINE | runs/p1-baseline/BASELINE.md | 下游冻结引用 |
| 参考实现 | runs/p1-baseline/reference.py | 正确性参考 |
| 计时脚本/样本 | bench_torch2.py, bench2.log | 复现分母 |

## 作业、资源与预算

none；2 次计时运行，卡 3。

## 下一步建议

进入 harness-port-baseline：以 `tilelang-mlir-ascend/examples/indexer/indexer_fwd.py` 为参考，在 operator worktree 的 `examples/indexer/indexer_fwd_v41.py` 实现 V4.1 bf16 版。
