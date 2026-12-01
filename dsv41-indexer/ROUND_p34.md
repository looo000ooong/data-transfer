# p34 轮次总结：harness 优化 P1–P8（0.37–0.77x → 0.49–0.87x）

日期：2026-12-01
交付文件：`dsv41-indexer/delivery/indexer_fwd_v41.py`
（sha256 `3ff5ed475c2026a2d70fd325743158408a6c9c55753e9300d482cc3de5392dfa`）
harness run：`runs/p33-develop/`（TASK.md、RESULT.md、attempts/a3-scanbound/CANDIDATE.py）

## 1. 背景

p33 已补齐 P1–P8 的功能完备性（无效槽、offset、K%64、C=0、B>1），但性能
0.37–0.77x。本轮按 harness develop 节点优化交付性能，固定口径不变：

- shape：`test.md` 的 P1–P8；`C=floor(L/r)`，`K=min(512,C)`
- prefill 行 i 可见 `floor((i+1)/r)`，decode 可见 C
- baseline：ops-transformer 9.2.0 源码构建（li920），amortized 计时
- baseline 调用：prefill `mask_mode=3`+`cmp_ratio=r`+`cmp_residual_k=L%r`；decode `mask_mode=0`

## 2. 起点分解（µs）

| case | score | mask | topk | full |
|---|---|---|---|---|
| P1 | 16.8 | 11.5 | 19.9 | 45.3 |
| P2 | 250.4 | 105.4 | 143.4 | 499.9 |
| P3 | 525.3 | 249.0 | 290.7 | 1060.2 |
| P4 | 13.6 | 6.2 | 15.1 | 33.8 |
| P5 | 16.2 | 8.0 | 17.1 | 42.6 |
| P6 | 16.2 | 43.7 | 30.1 | 66.7 |
| P7 | 11.5 | 4.5 | 12.0 | 26.2 |
| P8 | 9.4 | 3.9 | 12.0 | 22.3 |

结论：P2/P3 的 score 本身已超过 baseline 全流程；mask 与 topk 各占一大块；
decode 类 topk 固定开销明显。

## 3. 改动

### 3.1 修复无效槽填尾的确定性 bug

p33 的填尾用 masked `vsts`。**掩码全 false 时（all-valid 行，cl>=K，decode 常见）
输出不确定**。改为 `vsel` + 无掩码 `vsts`。

同时发现：用 1 元素共享缓冲 `cl_ub[0]` 做 `vld` + `vdupv` 取标量会读错
（1 宽缓冲的 64 lane 载入未定义）。标量广播必须用 64 宽缓冲。

### 3.2 mask 融进 topk

- topk kernel 新增 64 宽 `clv_ub`；行载入 UB 后，把 `lane >= cl` 的 lane
  用 `vsel` 写成 `-inf`，再 `mem_bar("VST_VLD")` + `PIPE_ALL`。
- `indexer_fwd_v41_topk*` 在 `n <= 32768` 时不再调用独立 mask kernel；
  `n > 32768` 仍走预 mask（流式 chunk 分支不扫描掩码）。
- 独立 `indexer_fwd_v41`（logits API）保持原语义，仍会 mask。

### 3.3 topk 只扫描可见 chunk

- 每行先算 `cnt_ub[0] = ceil(cl / ch)`；max/hist/compact 三遍的外层循环改为
  `T.serial(cnt_ub[0])`（运行时边界，refinement 原本就在用）。
- 越界部分本来就是 `-inf`，跳过不影响结果；prefill 平均少扫约一半。

### 3.4 mask kernel 用满 AIV

`_mask_kernel` 的 blocks 从 28 改为 56（AIV 数）。单独计时：
P2 128→74µs、P3 86→48µs、P6 9.7→5.9µs。

## 4. 精度

新 `TILELANG_CACHE_DIR` 下全部通过：

- `test_complete.py`：valid<K（63 个 -1、val=-inf）、C=0、K=511/512/256/100、offset=128
- `test_batched.py`：B=2/4/16 的 logits maxdiff 0、topk idx 一致
- 确定性：同一输入连跑 3 次输出完全一致（单 batch 与 batched 均验证）
- all-valid（cl>=K）行不再出现随机 -1

## 5. 性能（P1–P8，amortized µs）

| case | baseline | p33 起点 | 本轮 | ratio |
|---|---|---|---|---|
| P1 | 21.0 | 47.4 | 33.6 | 0.62 |
| P2 | 216.2 | 504.2 | 387.9 | 0.56 |
| P3 | 399.2 | 1062.4 | 819.7 | 0.49 |
| P4 | 17.6 | 50.2 | 22.7 | 0.77 |
| P5 | 18.9 | 34.8 | 25.6 | 0.74 |
| P6 | 19.7 | 39.6 | 24.1 | 0.82 |
| P7 | 20.7 | 25.9 | 23.8 | 0.87 |
| P8 | 19.6 | 26.2 | 23.6 | 0.83 |

本轮分解（µs，score / topk / full）：

| case | score | topk | full |
|---|---|---|---|
| P1 | 16.8 | 17.4 | 33.0 |
| P2 | 249.6 | 134.7 | 387.0 |
| P3 | 525.1 | 264.1 | 818.1 |
| P4 | 9.8 | 17.9 | 31.6 |
| P5 | 10.6 | 11.0 | 23.6 |
| P6 | 10.3 | 12.1 | 21.5 |
| P7 | 9.8 | 12.0 | 19.5 |
| P8 | 9.7 | 11.7 | 19.5 |

## 6. 结论与剩余差距

- P1–P8 从 0.37–0.77x 提到 **0.49–0.87x**；decode 类接近 baseline（0.74–0.87）。
- 剩余差距集中在 P2/P3：
  - score 249.6 / 525.1µs，地板 182 / 363µs（约 1.37x / 1.45x）。
    mchunks 扫描已近最优（m=4096,n=2048 最好 259；m=2048,n=2048 最好 139）；
    blk_n=256、qg=1 都更差。
  - topk 134.7 / 264.1µs；已按可见长度减半，进一步只能靠与 score 融合
    （p22–p32 已证明交织会打断 K 预取流水）。
- P1 的 topk 17.4µs 对 n=256 仍偏高（固定开销），是下一个小优化点。
