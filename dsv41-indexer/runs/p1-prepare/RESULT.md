# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p1-prepare
- node: prepare-environment
- task: runs/p1-prepare/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-25T16:15:00+08:00
- analysis_data: not_applicable（环境节点）
- accuracy_status: not_applicable
- performance_status: not_applicable
- regression_cause: none
- candidate_manifest: not_applicable
- porting_evidence: not_applicable
<!-- /harness-metadata -->

## 任务理解

绑定 162 的 Python/venv、TileLang、torch/torch_npu、CANN，并用最小 bf16 GEMM 验证编译+上板+比较链路。

## 输入身份与变更

- PROJECT r1、REQUIREMENTS r1、DECISIONS D1-D6
- operator worktree base 562cbc7c
- 无输入变更

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | runs/p1-prepare/probe.log（`PROBE_PASSED`） |
| 精度 | not_applicable | 环境探针，非目标算子 |
| 性能目标 | not_applicable | 本节点不测 |
| 采集完整性 | not_applicable | 无采集 |

探针：bf16 128×128×128 GEMM，max_abs=7.63e-06，ref_absmax=46.27。

## 交付清单

| 产物 | 路径 | 用途 |
| --- | --- | --- |
| 环境描述 | .workspace/environments/onboard/ubuntu162-ascend950pr/revisions/r1.md | 共享上板事实 |
| 项目绑定 | .workspace/dsv41-indexer/ENVIRONMENT.md | 后续节点复用 |
| 探针 | runs/p1-prepare/probe_bf16_gemm.py + probe.log | 可复现证据 |

## 作业、资源与预算

none；本节点 1 次编译 + 1 次运行，卡 3。
