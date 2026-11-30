# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p12-develop
- node: develop
- task: runs/p12-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-27T17:35:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: runs/p12-develop/CANDIDATE.md
<!-- /harness-metadata -->

## 结论

**路线 A（独立 topk kernel）已实现并交付，按值精确；但对 CANN 端到端仍落后，
大 prefill 约 0.56–0.68x。** 根因是 CANN `lightning_indexer` 把 score+topk 融合成
单 kernel，而我们分两个 kernel、logits 必须往返 GM。要追平需路线 C（融合），
架构上受限于当前 score kernel 的 N-split（单 block 拿不到整行）。

## 精度（硬条件：通过）

- abs-randn 6 shape：6/6 `set_ok`（值集合与 torch.topk 相同，值误差 0）。
- score logits pre-512：0/512 错行。
- score logits pre-1024：1/1024 行（row 300）为**并列值索引置换**，`valdiff=0`
  （值多重集完全一致）。并列值无法与 torch 的 tie-break 顺序强求一致，可接受。
- 输出升序 index，与 CANN 语义一致。

## 性能（端到端 vs CANN lightning_indexer，µs，卡 3，中位数）

| case | m | n | CANN | ours | CANN/ours |
| --- | --- | --- | --- | --- | --- |
| dec-512 | 1 | 512 | 35.0 | 35.6 | 0.98x |
| dec-4k | 1 | 4096 | 45.5 | 37.4 | 1.22x |
| dec-16k | 1 | 16384 | 47.1 | 52.4 | 0.90x |
| dec-32k | 1 | 32768 | 58.3 | 73.5 | 0.79x |
| dec-64k | 1 | 65536 | 61.4 | 86.3 | 0.71x |
| pre-16-2k | 16 | 2048 | 41.5 | 68.0 | 0.61x |
| pre-16-4k | 16 | 4096 | 63.5 | 41.0 | 1.55x |
| pre-128-4k | 128 | 4096 | 63.0 | 67.7 | 0.93x |
| pre-128-8k | 128 | 8192 | 82.6 | 104.5 | 0.79x |
| pre-512-8k | 512 | 8192 | 186.8 | 276.1 | 0.68x |
| pre-512-16k | 512 | 16384 | 271.1 | 473.4 | 0.57x |
| pre-1024-16k | 1024 | 16384 | 516.7 | 916.4 | 0.56x |

- 相比父候选 C6（torch.topk）：topk 单算子约快 1.5x，大 prefill 端到端
  1069.8 → 916.4 µs（pre-1024-16k）。
- 小 m 的 0.61x（pre-16-2k）是 topk kernel 固定启动/占空比开销，非算法问题。

## 关键实现坑（已修复，见 topk_clean.py 注释）

1. 选 bin 不能用 `vcmax(sel)+1`（k-th 落 bin0 时每级上爬）→ 改「`cum<=nk` 的 bin 个数」。
2. n>=65536 时 uint16 累积直方图溢出 → `cum_ub[127]=65535`。
3. `run_ub` 复位后同 VF 块内 `vld` 读到旧值 → 加 `mem_bar("VST_VLD")`。
4. `vsel` 不支持 bool 源 → 用数值 vsel + `vcmps(...,"ne")`。
5. 并列阈值补位 → 两遍法（保留所有 x>lo + 补 need=k-ngt 个 x==lo）。

## 未运行 / 在途

- 路线 C（score+topk 融合）：未实现。score kernel 当前 N-split，单 block 不持有整行
  logits，融合需重构为 block_Q>=64 的整行持有方案（p10 已证伪过一版）。
- 未做 msprof 诊断（本任务 diagnostics_required=false）。
