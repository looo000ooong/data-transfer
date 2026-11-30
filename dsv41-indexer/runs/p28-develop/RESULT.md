# 节点结果：topk 为何没被掩盖——不是 num_stages，是结构位置 + 整行依赖；AIV 空闲实测可吸收 ~100µs

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p28-develop
- node: develop
- operation: experiment
- task: 对话内（用户问 topk 没掩盖进去是不是 num_stages 多缓冲没开）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T15:35:00+08:00
- accuracy_status: n/a
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

回答「topk 没掩盖进 score，是不是没开 num_stages 多缓冲」。用两组实验区分
「流水开关问题」和「结构/依赖问题」。

## 实验 A：把能开的 num_stages 都开满（`fused_rowouter2_ps{2,3}.py`）

| 配置 | pre-16-4k | pre-128-8k | pre-512-16k | pre-1024-16k |
| --- | --- | --- | --- | --- |
| 基线 fused_rowouter2（Persistent num_stages=0） | 34.5 | 83.0 | 318 | **613** |
| Persistent num_stages=2 | 33.9 | 82.3 | 318.7 | **613.9** |
| Persistent num_stages=3 | 34.1 | 82.4 | 318.1 | **614.8** |

- 内层 `T.Pipelined(nt, num_stages=2)` 本来就已经是 2。
- 外层 `T.Persistent(..., num_stages=2/3)` **无任何变化**（613.9 / 614.8）。
- 正确性全过（set_ok/asc True，valerr ≤ 6.1e-5）。
- 结论：**不是 num_stages 没开**。编译器不跨 Persistent 的组做流水（body 内嵌 Pipelined + 跨组有状态）。

## 实验 B：score 的 AIV 空闲到底能不能被向量活填满（`probe_rowouter2_idle.py`）

在 score 的 kt 循环里插入 dn 次 dummy `vld+vadd`（结果写 scratch global 防死代码消除），
扫 dn 看墙是否被吸收。m1024 n16384。

| dn | aiv_vec | aiv | fixpipe | cube | 墙 |
| --- | --- | --- | --- | --- | --- |
| 0 | 372.1 | 509.0 | 470.3 | 397.2 | **513.9** |
| 32 | 398.5 | 505.6 | 470.9 | 397.2 | **514.2** |
| 64 | 422.7 | 505.6 | 471.2 | 397.2 | **512.9** |
| 128 | 470.8 | 522.8 | 472.4 | 397.2 | **530.1** |

- vec 从 372 涨到 **423（+51µs）墙完全不变**；涨到 471（+99µs）只涨 **16µs**。
- 即 score 的 AIV 在等 fixpipe（470）期间有 ~50–100µs 可被向量活吸收，**直到 vec 顶到 fixpipe 470 为止**。
- topk 的向量量约 95µs（p24：topk 加 vec +95），**正好落在可吸收区间内**。

## 实验 C：排除输出写回（`probe_rowouter2_noout.py`）

score-only 去掉每 kt 的 `dual_copy(ob→o)`（改为每组 flush 一次）→ 墙 **513.8**（原 513.3）。
- aiv_mte3 136µs **完全被藏住、不在关键路径**，不是瓶颈。

## 结论：topk 没掩盖的真因

1. **不是 num_stages**：内层已 2，外层 Persistent 开 2/3 无效。
2. **是结构位置 + 数据依赖**：topk 是 kt 循环之后的独立 `T.serial` 块（开头还有 `PIPE_ALL` barrier），
   它需要整行（全部 N 个 logits）才能开始，天然只能在该行 score 完成后跑；它没有 producer-consumer
   对可以流水，num_stages 对它无意义，所以填不进 score 阶段的 AIV 空闲。
3. **空闲真实存在**（实验 B）：score 的 AIV 等 fixpipe 时有 ~50–100µs 空档，topk 的 95µs 本可填进去。

## 可回收上限

把 topk 按 kt 分块、跨组 3-pass 流水塞进 score 的 kt 循环 → 墙 ≈ **525–530µs**（613 → ~530，省 ~85µs），
但仍略慢于 CANN 500（约 1.05x）。原因：CANN 把增量 top-k 写在 K 循环里、用 cross-core flag，
其 vector(300) < cube(363) 所以整体 cube-bound；我们即便完美交织，vec 也只能顶到 fixpipe 470，
墙由 max(fixpipe,cube,aiv) 决定，天花板 ~500–530。

## 决定

- 保留 C10（611µs）为当前最优交付。
- 跨组 3-pass 交织是唯一能把 613 拉回 ~530 的结构性改动，但收益 ~85µs、仍不反超 CANN，属大重写。
