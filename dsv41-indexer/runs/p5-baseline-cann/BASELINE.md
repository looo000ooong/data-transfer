# BASELINE（r2，CANN 分母）

- contract: operator-harness/baseline@2
- project_id: dsv41-indexer
- run_id: p5-baseline-cann
- revision: r2（取代 p1-baseline 的性能分母；正确性参考仍为 torch）
- readiness: ready
- environment: ubuntu162-ascend950pr r1，卡 3
- created_at: 2026-11-26T11:45:00+08:00

## 变更原因

用户 2026-11-26 指定：性能对比改用 `/home/w00933195/ops-transformer` 的 indexer 算子，torch 不再作为性能参考。

## 参考实现

- 算子：`cann_ops_transformer.lightning_indexer`（源码 `ops-transformer/attention/lightning_indexer_v2`，文档标注支持 Ascend 950PR）。
- 前置：`lightning_indexer_metadata`（shape 相关，可缓存；单独计时）。
- 调用：`lightning_indexer(q[1,m,32,128] bf16, k[1,n,1,128] bf16, w[1,m,32] fp32, topk=512, metadata=md, max_seqlen_q=m, layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=1)`。
- 输出：`sparse_indices [1,m,1,512] int32`、`sparse_values [1,m,1,512] fp32`。

## 比较范围

- CANN 算子 = score + topk（融合）；C2 = score + mask，不含 topk。
- 为公平比较，同时测 `C2 + torch.topk(512)`。
- `mask_mode=0`：不做 causal mask，与 C2 的 `compress_lens=n`（全可达）一致。
- 计时：同步 wall time，预热 5，重复 20，中位数；不含 metadata。

## 结果（µs）

| case | m | n | CANN | CANN metadata | C2 | C2+topk | C2/CANN | (C2+topk)/CANN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dec-512 | 1 | 512 | 36.3 | 61.6 | 20.7 | 38.2 | 1.75x | 0.95x |
| dec-4k | 1 | 4096 | 44.1 | 71.5 | 27.2 | 42.5 | 1.62x | 1.04x |
| dec-16k | 1 | 16384 | 49.7 | 68.6 | 30.2 | 48.7 | 1.65x | 1.02x |
| dec-32k | 1 | 32768 | 50.2 | 69.3 | 36.1 | 53.6 | 1.39x | 0.94x |
| dec-64k | 1 | 65536 | 54.0 | 70.4 | 48.4 | 65.4 | 1.12x | 0.83x |
| pre-16-2k | 16 | 2048 | 41.4 | 68.4 | 36.7 | 46.5 | 1.13x | 0.89x |
| pre-16-4k | 16 | 4096 | 47.7 | 74.3 | 46.7 | 58.2 | 1.02x | 0.82x |
| pre-128-4k | 128 | 4096 | 60.3 | 71.5 | 211.7 | 232.6 | 0.28x | 0.26x |
| pre-128-8k | 128 | 8192 | 74.9 | 78.1 | 407.5 | 433.6 | 0.18x | 0.17x |
| pre-512-8k | 512 | 8192 | 163.0 | 87.0 | 1561.5 | 1642.2 | 0.10x | 0.10x |
| pre-512-16k | 512 | 16384 | 280.8 | 87.6 | 3098.3 | 3385.9 | 0.09x | 0.08x |
| pre-1024-16k | 1024 | 16384 | 517.9 | 96.8 | 6199.4 | 6761.9 | 0.08x | 0.08x |

比值 = CANN / 实现；>1 表示实现更快。

## 使用规则

- 性能验收分母：CANN `lightning_indexer`（score+topk）。
- 公平口径：`C2 + torch.topk` vs CANN；`C2` 单独看时注明少了 topk。
- 正确性参考仍是 torch（CANN 只返回 topk，无法逐元素对拍）。
- metadata 成本单独列；若调用方无法缓存，需计入。
