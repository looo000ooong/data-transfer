# 节点结果：split-GEMM 把 fixpipe 470→284（score-only 513→494.8），但融合 kernel 受 UB 限制无法兑现

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p30-develop
- node: develop
- operation: experiment
- task: 对话内（用户「试一下吧」——先试交织 topk，失败后转攻 score 的 fixpipe）
- record_revision: 1
- status: completed
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 1. 交织 topk（p28 计划）实测失败

把 topk 整块移到 kt 循环内 `if kt==0: topk(g-num_blocks)`：**846µs**（原 613）。
去掉全部 24 个 `PIPE_ALL` 仍 845.9 → **不是 barrier，是大块代码打断 `num_stages=2` 的 K 预取流水**
（同 p26 拍平失败模式）。交织方向放弃。

## 2. split-GEMM：fixpipe 的真突破

把每 K tile 的 1 次 512-wide GEMM 拆成 2 次 256-wide GEMM（各 N-split 到 lg 的 128 宽半区），
epilogue 窗口仍是 512（每 AIV 256）。`probe_rowouter2_split13.py`（**正确**，max_abs_err 6.1e-5）：

| stages | score-only µs |
| --- | --- |
| 2 | 520.3 |
| 3 | 499.9 |
| 4 | **494.8** |

msprof（st4，m1024 n16384，µs）：cube 397 / **fixpipe 284**（原 470）/ mte2 **443**（原 324）/ vec 370.8 / aiv 495 / 墙 494.8。
- **fixpipe 470→284**（−40%），epilogue 保持 370（没有 blk256 的 772 惩罚）。
- 新瓶颈变成 **mte2 443**（2 次 256-row K copy，比 1 次 512-row 慢 37%）。
- score-only 513→**494.8**，已略快于 CANN 全流程 500。

### 踩过的坑（toolchain 限制）
- `T.gemm` 的 B 操作数切片**必须从 0 开始**：`k_l1[256:512]` 结果错（col err 140）。
- `dual_copy` 写**非零偏移的 strided 目标**（`lg[:,128:256]`）数据错位；但数据本身对
  （`got[:,128:256] == ref[:,256:383]`）→ 只是列映射错，用 **2 次输出 dual_copy** 修正。
- 2 个独立 lg buffer + 2-buffer epilogue → bisheng 后端 `Unsupported Inst must be hoisted`（无法绕过）。
- L1→L1 copy 不支持（`only __ubuf__/__gm__ ... can be dereferenced`）。

## 3. 融合 kernel 无法兑现

`fused_rowouter2_split13.py`（split score + 原 topk）：

| 配置 | pre-16-4k | pre-128-8k | pre-512-16k | pre-1024-16k |
| --- | --- | --- | --- | --- |
| 原 fused（st2） | 34.5 | 83.0 | 318 | **613** |
| split fused st2 | 32.9 | 80.2 | 324.4 | **629.7** |
| split fused st3 | 34.2 | — | — | **UB 溢出 257248** |
| split fused st4 | — | — | — | **UB 溢出 257248** |
| split fused st3 + ob 别名 | 33.9 | 86.5 | 341.2 | 657.9 |

- st≥3 **UB 溢出**（257248 > 253952，仅超 3.3KB）；st2 能跑但 split 在 st2 反而更慢（629.7 > 613）。
- 调 cap 1536 反而涨到 285920（UB 账目受 pipeline 影响，非单调）。
- 所以 split 的收益（需要 st4）**无法在融合 kernel 里兑现**。

## 结论

- split-GEMM 是 score 的真实优化（fixpipe −40%，score-only 494.8），但融合 kernel 受 UB 限制
  用不了 st3/4，e2e 无收益（629.7 > 613）。
- 即使能兑现，融合 = score 494.8 + topk ~110 = **~605**，仍慢于 CANN 500。
- **反超 CANN 的唯一前提仍是隐藏 topk**（score 已接近 cube 397 地板），而交织会打断流水（本节点 + p26 双重确认）。
- 当前最优交付仍为 C10（611µs）。
