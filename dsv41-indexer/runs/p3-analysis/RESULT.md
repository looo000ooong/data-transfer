# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p3-analysis
- node: analysis
- task: runs/p3-analysis/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-25T17:40:00+08:00
- analysis_data: runs/p3-analysis/diag.log; runs/p3-analysis/diag3.log; runs/p3-analysis/diag4.log
- accuracy_status: not_applicable
- performance_status: not_applicable
- regression_cause: none
- candidate_manifest: not_applicable
- porting_evidence: not_applicable
<!-- /harness-metadata -->

## 任务理解

定位 C1 的 prefill ~0.53x 差距，给出 develop 可执行的修改方案。

## 诊断结论

| 假设 | 实验 | 结果 | 判定 |
| --- | --- | --- | --- |
| H1 q/w 每 n-tile 重载 | C2：q/w 提到 m 循环外 | prefill 829.6 vs 831.4 µs | **否决** |
| H2 gemm 是瓶颈 | 去掉 T.gemm | 832.0 vs 831.8 µs | **否决**（Cube 与 Vector 重叠） |
| H3 epilogue 标量归约 | 只算 1 个头 | 144.1 vs 831.8 µs | **确认** |
| H3 根因：shared bank 冲突 | M-split `(blk_n/2, H)`，线程沿 i、内层 j，stride=32 floats → 全线程同 bank | N-split 后 4.6-5.1x | **确认** |
| H4 tile 太小 | blk_n 128→512 | 1.7-3.1x | **确认** |

## 关键数据

- m=128,n=4096：C1 831.8 → N-split blk_n=512 **179.0 µs**（torch 466.8，2.6x）
- m=512,n=16384：C1 13054.8 → N-split blk_n=512 **2561.1 µs**（torch 7180.2，2.8x）
- decode 也用 blk_n=512 最好：dec-64k 33.7 µs（torch 205.9，6.1x）

## 交给 develop 的方案（按优先级）

1. **P0（必做）**：gemm 输出改为 `acc(H, blk_n)`，`T.gemm(q_l1, k_l1, acc, transpose_B=True)`；`T.dual_copy(acc, logits_ub(H, blk_n//2))` 走 N-split；epilogue 读 `logits_ub[j, i]`。
2. **P0（必做）**：`blk_n=512`。
3. **P1（可选）**：`T.Pipelined` 覆盖 n-tile 循环，重叠 k 搬运与计算；预期收益小于 P0。
4. **P2（可选）**：block 数从 32 调到 56（Vector 核数）或按 case 分派；需实测。
5. 不需要做的：q/w 复用（H1 否决）、gemm 改造（H2 否决）。

## 验证计划

- 12/12 必选 case 精度（vs torch 参考，含 fake-quant）+ mask 校验。
- 逐 case 计时，目标 ≥1x torch；预期 2.7-11x。
- 新候选 C2，保留 C1 作为对照。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| 诊断日志 | diag.log（组件）、diag3.log（N-split）、diag4.log（blk_n 对比） |
| 诊断脚本 | diag.py, diag2.py, diag3.py, diag4.py, variant_c2.py |
| 结论 | 本文件 |
