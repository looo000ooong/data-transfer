# 候选清单（C6）

- contract: operator-harness/candidate@2
- project_id: dsv41-indexer
- run_id: p10-develop
- candidate_id: C6
- created_at: 2026-11-27T09:40:00+08:00
- status: validated（接口层）

## 源码

`repos/operator/examples/indexer/indexer_fwd_v41.py`，在 C5 之上新增：

```python
indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512, apply_mask=True)
    -> (sparse_indices [m, topk] int32, sparse_values [m, topk] fp32)
```

score 部分与 C5 完全相同（未改动），topk 由 `torch.topk` 完成，按值降序。

## 精度

- 自洽性：`indexer_fwd_v41_topk` 与 `torch.topk(indexer_fwd_v41(...))` **逐元素完全一致**。
- 与参考：索引差异 0.02–0.03%（仅边界并列），values 误差 ≤ 6.1e-5。

## 性能

| case | score | topk | 合计 |
| --- | --- | --- | --- |
| dec-64k | 20.9 | 27.5 | 48.5 |
| pre-128-8k | 56.1 | 29.5 | 85.6 |
| pre-512-16k | 285.1 | 278.3 | 563.5 |
| pre-1024-16k | 540.5 | 529.3 | 1069.8 |

## 限制

- topk 仍是 torch，未融合，未自研。
- 未支持 block_table/PA、mask_mode 3 的 cmp_residual_k。
