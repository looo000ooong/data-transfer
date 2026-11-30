# 节点结果：为什么融合后 CV 并行"没有收益"（msprof + 消融定位）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p22-analysis
- node: analysis
- operation: analyze
- task: 对话内（用户要求用探针二分定位融合后 CV 并行无收益的操作，给具体证据）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T09:45:00+08:00
- accuracy_status: n/a
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 结论先行

**TileLang 的 auto-schedule 确实把 topk 的向量藏进了 cube（CV 并行是开着的）。** 融合无收益的根因不是 CV 没并行，而是：
1. 融合强制 row-outer（group-outer），score 本身慢 169 µs（K 重读 2GB，mte2 66.6→574）；
2. topk 体放进 group 循环后，把 K 预取流水再拖慢 ~103 µs（mte2 574→677）。

## msprof 管道忙时（m=1024 n=16384，28 blocks，均值，µs）

| pipe | K-outer score（交付） | group-outer score | 融合 score+topk |
| --- | --- | --- | --- |
| **wall** | **495** | **666** | **816** |
| AIC cube | 363.1 | 363.1 | 363.1 |
| AIC mte1 | 249.0 | 315.9 | 298.6 |
| **AIC mte2** | **66.6** | **574.1** | **676.7** |
| AIC fixpipe | 404.9 | 233.1 | 257.9 |
| **AIV vec** | **340.4** | **339.4** | **457.3** |
| AIV mte3 | 121.9 | 125.2 | 133.8 |

来源：p16（K-outer）、`probe_gouter4 qg2`（group-outer）、`fused_fix`（融合）。

## 证据 1：CV 并行是开着的

融合 kernel：AIC 忙 806 / AIV 忙 815 / wall 816 → 两核几乎全程并行，wall ≈ 两者。
topk 的 AIV 向量增量（339→457，+118 µs）落在 AIC 的 806 µs 窗口内，**被掩盖**。

## 证据 2：score 结构代价（+169 µs）

- group-outer 每行组重读全部 K：512 组 × 4 MB ≈ **2 GB**（K-outer 仅 64 MB）→ mte2 66.6→574.1。
- group-outer 只用 1 个 L0C 累加器（2×128KB 放不下第二个组）→ 丢 gemm/fixpipe 乒乓。

## 证据 3：topk 体拖慢 K 流水（+103 µs）

- 同 group-outer：无 topk mte2=574.1；带 topk mte2=676.7。
- 消融：`fused_pv`（PIPE_ALL→PIPE_V）818.8、`fused_nodep`（topk 不依赖本组 GM 写）808.7 → **不是 barrier、也不是 GM 往返**；`fused_notopk` 704，topk 净加 101。

## 证据 4：K 重读不是唯一瓶颈

`probe_gouter4`：qg=2 → 662.6，qg=4（行组 512→256，K 重读 2GB→1GB）→ **644.7（仅省 18 µs）**。即使砍半 K 重读，依赖链停顿仍在，融合仍赢不了。

## 证据 5：CANN 为何能融合

- CANN mte2=362 < cube 363（p16）——同样 row-outer 重读 K，但从 L2 拿到 ~5.5 TB/s（我们 ~3.5 TB/s），K 重读藏在 cube 下。
- CANN 的 topk 是**增量 top-k 直接写在 K 循环里**，没有独立向量体、没有 GM 往返。

## 可靠性标注

- `fused_rep2/rep4`（重复直方图）1637/1383 非单调，是编译器寄存器溢出/调度伪影，**不可作为缩放证据**。
- 改用合成向量 pass：`fused_vx1/2/4` = 814/830/844（每 pass ~25 µs 只加 9–16 µs）→ 部分重叠，可靠。

## 下一步（对症的融合改法）

group-outer 双累加器 + qg=4：qg=4 时单累加器已占满 L0C，需把 blk_n 降到 256 才能双缓冲——但 512B 行 stride 会触发 epilogue 1.8x 惩罚（p21）。需先验证「双缓冲收益 > stride 惩罚」。若不可行，则融合路线在 TileLang 内无解，保留 C10。
