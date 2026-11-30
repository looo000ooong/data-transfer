# 节点结果：跨组交织 topk 实测——守卫块打断流水(846µs)，且 score-only 513 > CANN 全流程 500，隐藏 topk 无法反超

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p29-develop
- node: develop
- operation: experiment
- task: 对话内（用户「试一下吧」——按 p28 结论实现把 topk 交织进 score 的 kt 循环）
- record_revision: 1
- status: completed
- accuracy_status: partial
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

按 p28 的空闲穿刺结论，尝试把 topk 交织进 score 的 kt 循环，看能否把 613 拉回 ~513。

## 实现 1：守卫块（`fused_rowouter2_il.py`）

把 topk 整块移到 kt 循环内，`if kt==0: if g>=num_blocks: topk(g-num_blocks)`，
最后一组在循环后 `if g+num_blocks>=nrt: topk(g)`。

| case | set_ok | e2e µs |
| --- | --- | --- |
| pre-16-4k | True | 38.2 |
| pre-128-8k | True | 105.0 |
| pre-512-16k | **False** | 439.7 |
| pre-1024-16k | True | **846.7** |

- 比基线 613 **慢 233µs**。
- pre-512 有 bug：每个 block 的**首组**（g<num_blocks 且非末组）topk 漏做。

## 实现 2：去掉全部 24 个 `PIPE_ALL`（`fused_rowouter2_ilnb.py`，仅时序诊断）

| case | set_ok | e2e µs |
| --- | --- | --- |
| pre-1024-16k | True | **845.9** |

- 与实现 1 几乎一致 → **不是 barrier 的锅**。
- 真因：大块代码塞进 `num_stages=2` 的 kt 循环，**K 预取双缓冲被打断**（循环体不再均匀），
  与 p26「拍平必慢 248」同一失败模式。
- 正确性：去 barrier 后 pre-512 set_ok 变 True（时序巧合），但性能仍是 846。

## 决定性结论：隐藏 topk 无法超过 CANN

- 我们 **score-only = 513µs**（p24/p27）。
- CANN **score+topk 全流程 = 500µs**（C10 e2e pre-1024-16k 611.3/500.4）。
- 即 **CANN 的完整算子比我们单独的 score 还快**。把 topk 藏到 0 成本，我们最好也只有 513 > 500。
- 所以「topk 没掩盖」不是我们落后 CANN 的根因；根因是 **score 本身慢**：
  - 我们 cube 397（91.5% MFU，已近峰值）vs CANN cube 363；
  - 我们 fixpipe 470（UB 带宽，blk512）vs CANN fixpipe 224（S2=128 小 tile，8.9TB/s）。
  - CANN vector 300 < cube 363 → cube-bound 480；我们 vector 485 > cube 397 → AIV-bound 613。

## 真正要攻的方向

要让 score < 500，必须降 fixpipe（小 tile），同时不触发 epilogue 惩罚：
- p25 已证 blk256 fixpipe 246（好），但 epilogue vec 772（坏，+400µs）。
- 若能把 blk256 的 epilogue 修回 ~372，则 score ≈ max(cube 397, fixpipe 246, epi 372) ≈ **~400**，
  再加 topk（可藏）→ ~450–500，**才可能反超 CANN**。
- 待查：blk256 epilogue 为何 vec 翻倍（nchunk 4→2，`for j in T.serial(H)` 的每迭代开销翻倍？
  还是 j 方向 shared bank conflict？padding 行宽无效已排除 stride 因素，指向迭代数/归约结构）。

## 决定

- 交织 topk 方向（守卫块/去 barrier）失败，不采用。保留 C10（611µs）。
- 下一步唯一有希望反超 CANN 的方向：**修 blk256 epilogue**，让 score 进入 ~400。
