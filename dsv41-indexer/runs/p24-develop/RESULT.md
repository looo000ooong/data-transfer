# 节点结果：row-outer 融合（4 行/K tile + 双累加器 + lean topk）——打平，未采用

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p24-develop
- node: develop
- operation: experiment
- task: 对话内（用户质疑「融合最优应能掩盖到 497，为何仍 600+」）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T10:40:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

用户质疑 p23 的「融合上限 = 非融合」结论：既然非融合 score 是 497、topk 只有 ~114，
融合后 topk 应能完全掩盖进 score 的 cube，墙应 ≈ 497，为何实际还是 600+。

本节点按用户直觉构造「真正可融合的最优结构」并实测：
row-outer，每个 K tile 复用 **4 行**（2 个 2 行组），2 个 L0C 累加器乒乓，
blk_n=512 保持 1KB lg stride；topk 用 C10 的 **lean** 实现（累加器留寄存器）。

## score-only 探针（`probe_rowouter2`，m=1024 n=16384，µs）

| 结构 | µs |
| --- | --- |
| K-outer（C10 交付） | 497 |
| **row-outer 4 行/K tile，2 lg 缓冲（nlg=2）** | **512.8** |
| row-outer 4 行/K tile，共享 1 个 lg（nlg=1） | 675.2 |

- 4 行/K tile 把 K 重读从 2GB 降到 1GB，score 从 group-outer 的 666 拉回 **513**（接近 K-outer 497）。
- **2 个 lg 缓冲是必需的**：共享 1 个 lg 破坏乒乓，退化到 675。

## qg=4 + 双累加器 + padding 探针（`probe_gouter_pad`，µs）

| 配置 | 结果 |
| --- | --- |
| qg4 blk256 nacc2 pad256 | UB 溢出（266240 > 253440） |
| qg4 blk256 nacc2 pad128 | 681.9（仍是 512B stride 惩罚） |
| qg2 blk512 nacc2 pad256 | 615.0 |

结论：qg=4 + 双累加器 + 1KB stride 在 UB 容量上不可行（lg 2×128×256 floats 太大）。

## 融合 kernel（`fused_rowouter2`）

结构 = probe_rowouter2 的 score + lean topk（每 4 行分 2 轮、每轮 2 行 M-split，
a_ub 每 AIV 1 行 64KB）。**正确性全过**（set_ok/asc True，valerr ≤ 6.1e-5）。

e2e（µs，ours / C10 非融合）：

| shape | fused_rowouter2 (lean) | fused PIPE_V | C10 非融合 |
| --- | --- | --- | --- |
| pre-16-4k | 36.1 | 34.5 | **25.3** |
| pre-128-8k | 84.0 | 83.0 | **63.0** |
| pre-512-16k | 321.0 | 318.0 | 322.1 |
| pre-1024-16k | 613.0 | 613.5 | **611.3** |

- 大 shape 融合**打平**（613 vs 611），小 shape 仍更差（融合固定开销）。
- 把 topk 从旧 fused_fix 的逐块 barrier 改成 lean 后，大 shape 从 658 → 613。
- 把 topk 内部 barrier 改 PIPE_V（让 AIC 提前跑下一组 cube）只带来噪声级变化（613.5）。

## msprof 定位（m1024 n16384，µs）

| 版本 | aic | cube | mte2 | fixpipe | aiv | aiv_vec |
| --- | --- | --- | --- | --- | --- | --- |
| fused（旧 topk） | 630 | 397 | 332 | 465 | 645 | 501 |
| fused（lean topk） | 590 | 397 | 446 | 468 | **601** | **467** |

- 墙 = AIV（601）≈ aic（590），二者已并发，但**都是 ~600**。
- AIV vec 467 = epilogue 340 + topk 127。**AIV(467) > cube(397)** → 融合 kernel 是 **vector-bound**。

## 回答「为何掩盖不到 497」

1. **497 是 K-outer score**（AIC-bound，epilogue 340 藏在 cube 397 下）。融合必须 row-outer
   （一个 block 要拿到整行 logits 才能 topk），score 变 513。
2. 融合后 AIV 要做 **epilogue 340 + topk 127 = 467**，已超过 cube 397。所以融合的物理地板是
   **max(AIV 467, cube 397) = 467**，不是 497/513。
3. 即便 467 也拿不到：TileLang 在 loop-body 边界同步所有 pipe，topk 无法与下一组 cube 重叠，
   实测 613；改 PIPE_V 无效（仍是 613）。
4. 要到 467 必须手动 `T.ascend_cross_core_set_flag/wait_flag` 双缓冲流水（CANN 式），
   属大重写，天花板 467（≈1.07x CANN 500）。

## 结论

- row-outer 4 行/K tile + 双累加器把可融合 score 拉到 513（用户直觉方向正确）。
- 但融合后 AIV（epilogue+topk=467）> cube（397），叠加 TileLang 同步开销，实测 **613 = 打平 C10**。
- **保留 C10（611µs）为交付最优**；融合路线在 TileLang 自动调度下无法超过非融合。
- 唯一剩余路径：手动 cross-core flag 双缓冲流水，地板 ~467，需大重写。
