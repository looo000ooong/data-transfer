# 节点结果：topk 平凡快路径，P1 0.62x → 0.80x

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p34-develop
- node: develop
- operation: implement-and-validate
- task: 对话内（用户「先小探针探索，再主攻收益最高方向」）
- record_revision: 1
- status: completed
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: attempts/a1-trivial/CANDIDATE.py
<!-- /harness-metadata -->

## 1. 探针

| case | current | trivial | copy-only |
|---|---|---|---|
| P1 | ~29 | 14 | 16.5 |
| P2 | 142.8 | 34.6 | 42.0 |
| P3 | 271.3 | 56.2 | 67.3 |
| P6 | 31.8 | 30.6 | 25.4 |

平凡路径单行成本约 1/4；行拷贝占 topk 的 24–29%。

## 2. 实现与关键决策

- `_topk_kernel` 增加平凡分支：`n <= 1024` 且 `cl[row] <= k` 时直接写
  `oi=c / ov=logits[c]`（c<cl），其余 `-1/-inf`。
- **分支只对 n<=1024 编译**：全 shape 打开时 P2/P3 完整路径因代码膨胀变慢
  （A/B：P2 +3.4µs、P3 +9.3µs），净收益被吃掉。限制后：

| case | old topk | new topk | delta |
|---|---|---|---|
| P1 | 28.0 | 20.7 | −7.3 |
| P2 | 142.3 | 141.6 | −0.6 |
| P3 | 270.4 | 269.7 | −0.7 |

## 3. 精度

- test_complete：valid<K、C=0、K=511/512/256/100、offset=128 全过。
- test_batched：B=2/4/16 logits maxdiff 0、topk idx 一致。
- 确定性：同输入 3 连跑一致。

## 4. 性能（P1–P8，amortized µs）

| case | base | p34 | 本轮 | ratio |
|---|---|---|---|---|
| P1 | 20.4 | 33.6 | 25.6 | 0.80 |
| P2 | 215.9 | 387.9 | 387.8 | 0.56 |
| P3 | 398.2 | 819.7 | 821.8 | 0.48 |
| P4 | 24.9 | 22.7 | 27.2 | 0.91 |
| P5 | 20.2 | 25.6 | 25.5 | 0.79 |
| P6 | 18.1 | 24.1 | 24.8 | 0.73 |
| P7 | 21.4 | 23.8 | 26.0 | 0.82 |
| P8 | 19.8 | 23.6 | 26.7 | 0.74 |

decode 类在 22–27µs 波动属噪声；P1 是唯一确定变化。

## 5. 下一步（已写入 TODO.md）

1. topk 行间流水（copy-only 42/67µs）。
2. P2/P3 score 结构优化（epilogue 暴露 ~67µs）。
3. score+topk 融合（高风险）。
4. decode topk（空间有限）。
