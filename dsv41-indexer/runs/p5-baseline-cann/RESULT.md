# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p5-baseline-cann
- node: establish-baseline
- task: runs/p5-baseline-cann/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-26T11:45:00+08:00
- analysis_data: runs/p5-baseline-cann/bench.log
- accuracy_status: not_applicable
- performance_status: not_applicable
- regression_cause: none
- candidate_manifest: not_applicable
- porting_evidence: not_applicable
<!-- /harness-metadata -->

## 结果

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| CANN 算子在 950 可运行 | passed | probe2.log（PROBE_OK） |
| 12 case 计时 | passed | bench.log |
| baseline 更新 | passed | BASELINE.md r2 |

## 关键结论

- decode：C2 单独 1.1-1.8x CANN；加 torch.topk 后 0.8-1.0x，基本同档。
- prefill：C2 0.08-0.28x CANN（CANN 快 3.5-12x）。
- CANN metadata 61-97 µs，需按 shape 缓存。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| BASELINE r2 | runs/p5-baseline-cann/BASELINE.md |
| 探针 | probe_cann.py, probe2.log |
| 计时 | bench_cann.py, bench.log |

## 下一步建议

prefill 差距是主要问题；P3 已证伪 q 重载/gemm，剩余方向：block_Q 堆叠（K 复用）、causal/K 块裁剪、更大 tile。需要用户确认是否继续优化。
