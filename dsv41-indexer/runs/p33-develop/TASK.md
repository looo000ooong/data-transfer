# 任务：p33-develop — 用 harness 优化 P1–P8 交付性能

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: dsv41-indexer
- run_id: p33-develop
- node: develop
- operation: implement-and-validate
- parent_candidate: delivery/indexer_fwd_v41.py @ 298b78e6（p33 完备性版本）
- record_revision: 1
<!-- /harness-metadata -->

## 目标

以 `/home/w00933195/test.md` 的 P1–P8 为固定 shape，交付性能尽可能接近
ops-transformer 9.2.0 baseline（amortized）。语义只做 bf16 indexer。

## 固定 baseline（本轮口径，不可与旧 dec-/pre- 数字混比）

| case | B | S | L | r | C | K | baseline µs |
|---|---|---|---|---|---|---|---|
| P1 | 1 | 512 | 512 | 2 | 256 | 256 | 21.0 |
| P2 | 1 | 4096 | 4096 | 2 | 2048 | 512 | 217.7 |
| P3 | 4 | 2048 | 2048 | 1 | 2048 | 512 | 396.7 |
| P4 | 1 | 1 | 2048 | 1 | 2048 | 512 | 25.7 |
| P5 | 16 | 1 | 4096 | 2 | 2048 | 512 | 21.1 |
| P6 | 1 | 1 | 65536 | 2 | 32768 | 512 | 20.9 |
| P7 | 1 | 1 | 32768 | 1 | 32768 | 512 | 20.0 |
| P8 | 1 | 1 | 32768 | 1 | 32768 | 512 | 19.4 |

baseline 调用：prefill `mask_mode=3` + `cmp_ratio=r` + `cmp_residual_k=L%r`；
decode `mask_mode=0`。计时 amortized。

## 当前候选分解（µs）

| case | score(mask) | score(nomask) | mask | topk | full |
|---|---|---|---|---|---|
| P1 | 28.3 | 16.8 | 11.5 | 19.9 | 45.3 |
| P2 | 355.9 | 250.4 | 105.4 | 143.4 | 499.9 |
| P3 | 774.3 | 525.3 | 249.0 | 290.7 | 1060.2 |
| P4 | 19.8 | 13.6 | 6.2 | 15.1 | 33.8 |
| P5 | 24.2 | 16.2 | 8.0 | 17.1 | 42.6 |
| P6 | 59.9 | 16.2 | 43.7 | 30.1 | 66.7 |
| P7 | 16.0 | 11.5 | 4.5 | 12.0 | 26.2 |
| P8 | 13.3 | 9.4 | 3.9 | 12.0 | 22.3 |

## 本轮假设（按顺序）

1. **A1：topk 自带边界排除，去掉独立 mask pass。**
   topk kernel 已拿到每行可见长度 `cl`；在 max/hist/compact 三遍里把
   `lane >= cl` 的 lane 置 `-inf`，即可等价于预先 mask，省掉整个 mask kernel。
   预期：P2 −105、P3 −249、P6 −44、P1 −11.5µs。
2. A2：score kernel 对 n=2048 的 prefill（P2/P3）效率（当前 250/525 vs 地板 182/363）。
3. A3：topk 只扫描 `ceil(cl/64)*64` 列，进一步减少 prefill 的 topk 计算。

## 验收

- 必选精度：`test_complete.py`（无效槽/K%64/C=0/offset）、`test_batched.py`（B>1）
  全部通过；P1–P8 的 topk 结果与 mask 版本一致。
- 性能：amortized，P1–P8 全部记录；不得慢于父候选。
- 诊断：保留每 case 的 score/mask/topk 分解。

## 预算

- 每个假设一次实现 + 一次精度/性能验证；失败则记录原因交 analysis。
- 设备：card 3；每个候选使用新的 `TILELANG_CACHE_DIR`。
