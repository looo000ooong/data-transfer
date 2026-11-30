# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p11-analysis
- node: analysis
- task: runs/p11-analysis/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-27T10:20:00+08:00
- accuracy_status: not_applicable
- performance_status: not_run
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 结论

**没有到 roofline。** 但 score 与 topk 的“没到”是两种完全不同的原因：

1. **score：墙钟 1.49x，但 cube 管道本身已经 100% 到地板。**
   pre-1024-16k：实测 540.5 µs，cube 地板 363.6 µs，MFU 67.3%。
   msprof 显示 28 个 block 的 cube 忙时均值 **363.1 µs ≈ 地板 363.6 µs（99.9%）**。
   也就是说“cube 还能算得更快”已经不成立；差的 177 µs 是 cube 只有 71.7% 占空比，
   即 AIC 在等 fixpipe/epilogue 的**重叠损失**，不是计算本身。
2. **fixpipe 是并列限制项。** 均值 360.9 µs、最差 block 412.8 µs，已经超过该 block 的
   cube 忙时。L0C→UB 的 `dual_copy` 是下一个真正的墙。
3. **topk：离带宽地板 11.9x，BWU 只有 8.4%。** 529.3 µs 对 44.6 µs 的“至少读一遍”下界；
   它是选择/排序受限，不是访存受限。CANN 把 score+topk 做到 517.9 µs（比我们 score 一项还快），
   直接证明这 ~500 µs 不是任务固有成本。
4. **小 shape 不在 roofline 讨论范围内。** dec-512（17.2 µs vs 0.09 µs）和 pre-16-4k
   （20.6 vs 1.4）都是固定启动/占空比受限，地板小于 1.5 µs，任何计算优化都动不了它们。

## 剩余头寸（按性价比）

| # | 改动 | 当前 | 目标 | 端到端收益 | 依据 |
| --- | --- | --- | --- | --- | --- |
| 1 | 自研 topk kernel（替换 torch.topk） | 529 µs | 100–150 µs | 1069.8 → ~650–700 µs（1.5–1.6x） | BWU 8.4%，地板 44.6 µs |
| 2 | 降 fixpipe 字节（logits 以 bf16 落 UB） | 360.9 µs | ~180 µs | score 540 → ~450 µs | fixpipe 71.2%，与 cube 并列 |
| 3 | 提升 AIC/AIV 重叠（cube 占空比） | 71.7% | ~95% | score 540 → ~400 µs | cube 忙时已等于地板，差在等待 |
| 4 | 小 shape 固定开销 | 17–21 µs | 不变 | 无 | 地板 <1.5 µs，属启动开销 |

注意 #2 与 topk 精度冲突：logits 存 bf16 会让 values 误差从 6e-5 涨到 ~0.5；
若 topk 改成 kernel 内选择、values 用 fp32 重算，则 #2 可解。

## 证据

- score roofline：`runs/p11-analysis/*-score.json` + `calculate_roofline.py`
- topk 带宽：`topk_bytes.csv` + `calculate_bwu.py`
- score pipe：`runs/p9-develop/prof17/OPPROF_20261126155927_QHYJVOVBVALAKZSS/`
- 汇总表：`runs/p11-analysis/ANALYSIS_DATA.md`
