# 候选 C7：score + 自研 TileLang topk（升序 index）

<!-- harness-metadata -->
- contract: operator-harness/candidate@4
- candidate_id: C7
- parent: C6 (runs/p10-develop)
- run_id: p12-develop
- created_at: 2026-11-27T16:30:00+08:00
<!-- /harness-metadata -->

## 变更

- 新增 `topk_tl(logits, k)`：Ascend SIMD 逐行精确 top-k（k<=n）。
  - 算法：max → 128-bin 累积直方图（chistv2, scale 127/max）→ 向量化选 bin →
    `vscatter` 压缩候选 `>= lo` → 3 级细化 → 两遍输出压缩（保留所有 x>lo，
    用 x==lo 并列值补足 k）→ 升序 index。
  - 网格 56 AIV block，CAP=8192，NL=3。
- `indexer_fwd_v41_topk` 由 `torch.topk` 改为 `topk_tl`，返回升序 index。

## 源码身份

| 文件 | sha256 |
| --- | --- |
| runs/p12-develop/topk_clean.py | 8120089319c2e11e45ec169cb35a62669f3c7ef533eb2adc931dc74795085ff8 |
| repos/operator/examples/indexer/indexer_fwd_v41.py | 10396fcff98df7df6422dc5c78af52380fa25dca9706b5a83972f8341aa75f24 |

## 执行入口

```python
from indexer_fwd_v41 import indexer_fwd_v41_topk
idx, val = indexer_fwd_v41_topk(q, k, weights, compress_lens, topk=512)
# idx [m,512] int32 升序, val [m,512] fp32
```

## 复现

- 精度：`runs/p12-develop/test_gt.py`（abs-randn 6 shape + score logits pre-512/pre-1024）
- 性能：`/tmp/p12/bench_vs_cann.py`（对 CANN lightning_indexer，12 case）
