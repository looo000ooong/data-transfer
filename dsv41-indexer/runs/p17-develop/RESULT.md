# 节点结果：topk 整行驻 UB（C9）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p17-develop
- node: develop
- operation: implement
- task: 对话内（topk 单遍 GM 读）
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T15:55:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 改动（C8 → C9）

topk kernel：把整行 logits 一次性读进 UB（`a_ub = alloc_shared((n,))`），
三个全量 pass（max / histogram / compact）改为读 UB 而非每 chunk 从 GM 重读。
GM 读从 3 遍降到 1 遍。算法不变（128-bin 直方图 + 3 级细化 + 两遍输出，NL=3 必须保留）。

## 结果（同卡，ours/CANN）

| case | C8 e2e | C9 e2e | topk C8 | topk C9 | maxdiff |
| --- | --- | --- | --- | --- | --- |
| pre-1024-16k | 870.9 | **821.0** | 356.6 | **321.9** | 6.1e-5 |
| pre-512-16k | 456.7 | **433.8** | 198.1 | **175.9** | 6.1e-5 |

- topk -10%，e2e -5.7%；正确性不变（maxdiff 6.1e-5，与 C8 相同）。
- NL=2/1 实测**不正确**（vdiff 1e-2 / 4.5e-2），3 级细化必须保留。

## 结论

topk 是 vector-bound，不是 GM-read-bound：单遍 GM 读只换来 10%。
e2e/CANN：pre-1024-16k 1.59x（C8 1.69x），pre-512-16k 1.55x。
后续要再降需去掉 max pass（radix on orderable key）或融合；见 p16 的 vector-bound 分析。
