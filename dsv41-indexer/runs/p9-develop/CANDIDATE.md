# 候选清单（C5）

- contract: operator-harness/candidate@2
- project_id: dsv41-indexer
- run_id: p9-develop
- candidate_id: C5
- created_at: 2026-11-26T16:05:00+08:00
- status: validated

## 源码

`repos/operator/examples/indexer/indexer_fwd_v41.py`（worktree `codex/dsv41-indexer/operator`，未 commit）

相对 C4 的改动（只动 cube 侧，未动 topk / mask 语义 / host 接口）：

1. **block_Q=2**：2 个 query 行堆叠成一个 GEMM，M = 2×32 = 64（原来 M=32），
   Cube 的 128 行 tile 利用率从 1/4 提到 1/2。
2. **epilogue 保持 256 宽的 UB 行**：blk_n 仍为 512，`logits_ub` 为 (64, 256)，
   避免 blk_n=256 时 128 float 行距（512B）导致的 vector 效率下降（实测慢 1.8x）。
3. **工作单元细化**：`mchunks` 由 `896//nt`（m≥512）或 `224//nt`（m<512）决定，
   并保证每组 ≥2 个 group（ping-pong 有效）。pre-1024-16k 从 128 单元提到 512 单元，
   28 核负载不均衡从 14% 降到 ~3%。
4. q 以 `(m*h, d)` 传入内核（host 侧 reshape，对外接口不变），使 2 行的 q 可用一次
   2-D MTE 描述符搬入。
5. m == 1（decode）仍走 C4 的 256 宽 + K 常驻 L0B 路径。

## 精度

- 12/12 必选 case：max_abs 1.5e-5 ~ 6.1e-5。
- 3 个 masked case（cl = 0.5n / 0.99n / 0.37n）：可见区同量级，masked 区全 -inf。
- 证据：`runs/p8-develop/final_validate.py`、`final_mask_check.py`（对最终交付文件运行）。

## 性能（µs，卡 3，warmup 5 / rep 20 中位数）

| case | m | n | C2 | C4 | C5 | C2→C5 | CANN | CANN/C5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dec-512 | 1 | 512 | 20.7 | 17.4 | 18.3 | 1.13x | 36.3 | 1.98x |
| dec-4k | 1 | 4096 | 27.2 | 21.4 | 21.7 | 1.25x | 44.1 | 2.03x |
| dec-16k | 1 | 16384 | 30.2 | 22.2 | 22.0 | 1.37x | 49.7 | 2.26x |
| dec-32k | 1 | 32768 | 36.1 | 18.3 | 18.8 | 1.92x | 50.2 | 2.67x |
| dec-64k | 1 | 65536 | 48.4 | 21.0 | 20.6 | 2.35x | 54.0 | 2.62x |
| pre-16-2k | 16 | 2048 | 36.7 | 21.9 | 17.9 | 2.05x | 41.4 | 2.31x |
| pre-16-4k | 16 | 4096 | 46.7 | 21.1 | 23.1 | 2.02x | 47.7 | 2.06x |
| pre-128-4k | 128 | 4096 | 211.7 | 44.8 | 37.1 | 5.71x | 60.3 | 1.63x |
| pre-128-8k | 128 | 8192 | 407.5 | 73.8 | 53.7 | 7.59x | 74.9 | 1.39x |
| pre-512-8k | 512 | 8192 | 1561.5 | 220.7 | 159.3 | 9.80x | 163.0 | 1.02x |
| pre-512-16k | 512 | 16384 | 3098.3 | 416.2 | 284.0 | 10.91x | 280.8 | 0.99x |
| pre-1024-16k | 1024 | 16384 | 6199.4 | 788.0 | 543.0 | 11.42x | 517.9 | 0.95x |

## 与 roofline 的关系

- pre-1024-16k：F=137.44 GFLOP，543 µs → 253 TFLOPS，**MFU 67%**（C2 5.9% → C4 46% → C5 67%）。
- 条件 roofline 地板 364 µs（cube）→ 剩余 1.49x。
- msprof（prof17）：cube **71.7%**、fixpipe 71.3%、AIV vec 67.2%、MTE1 46.5%、MTE2 31.0%。
  cube 忙时 382 µs ≈ 地板 364 µs → **cube 本身已到 roofline 的 95%**。

## 已知限制

- `NUM_BLOCKS = 28` 绑定 950PR AIC 数。
- 要求 `n % 512 == 0`、`m % QG == 0`（m≥2 时 QG=2）。
- 未融合 topk，仍写全量 `[m,n]` logits。
- fixpipe（L0C→UB 的 dual_copy）已与 cube 同高（71%），是下一个共同瓶颈。
