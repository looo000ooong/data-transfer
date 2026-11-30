# 候选清单（C4）

- contract: operator-harness/candidate@2
- project_id: dsv41-indexer
- run_id: p8-develop
- candidate_id: C4
- created_at: 2026-11-26T15:10:00+08:00
- status: validated

## 源码

- `repos/operator/examples/indexer/indexer_fwd_v41.py`（worktree `codex/dsv41-indexer/operator`，base 562cbc7c，未 commit）
- 相对 C2 的改动：
  1. epilogue：`T.SimtVF` 标量归约 → `T.SimdVF` + `T.simd.vrelu/vmuls/vadd`（真 vector，vf_ratio 0 → 1）。
  2. mask kernel：逐元素 `idx//n`/`idx%n` → 按行、`cl[row] >= n` 早退、整块 `T.copy` 写 -inf。
  3. 循环交换：K tile 常驻 L1，外层遍历 K tile、内层遍历 query 行（K 复用）。
  4. ping-pong 双缓冲（acc/logits/out 各 2 份），AIC gemm 与 AIV epilogue 重叠。
  5. grid 从 32 blocks 改为 28（= AIC 数），消除 2 波不均衡；工作单元细分为 (kt, 行块)，mchunks=min(m,32)。
  6. m ≤ 128 走 256 宽 K tile + K 常驻 L0B 的变体（decode/小 prefill 更快）。

## 精度

- 12/12 必选 case：max_abs 1.5e-5 ~ 6.1e-5（参考 `runs/p1-baseline/reference.py: ref_score`，输入已 fp4 fake-quant）。
- 3 个 masked case（cl = 0.5n / 0.99n / 0.37n）：可见区 max_abs 4.6e-5 ~ 6.1e-5，masked 区全部 -inf。
- 证据：`runs/p8-develop/final_validate.py`、`final_mask_check.py`。

## 性能（µs，卡 3，warmup 5 / rep 20 中位数）

| case | m | n | C2 | C4 | 加速 | CANN | CANN/C4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dec-512 | 1 | 512 | 20.7 | 17.4 | 1.19x | 36.3 | 2.09x |
| dec-4k | 1 | 4096 | 27.2 | 21.4 | 1.27x | 44.1 | 2.06x |
| dec-16k | 1 | 16384 | 30.2 | 22.2 | 1.36x | 49.7 | 2.24x |
| dec-32k | 1 | 32768 | 36.1 | 18.3 | 1.97x | 50.2 | 2.74x |
| dec-64k | 1 | 65536 | 48.4 | 21.0 | 2.30x | 54.0 | 2.57x |
| pre-16-2k | 16 | 2048 | 36.7 | 21.9 | 1.68x | 41.4 | 1.89x |
| pre-16-4k | 16 | 4096 | 46.7 | 21.1 | 2.21x | 47.7 | 2.26x |
| pre-128-4k | 128 | 4096 | 211.7 | 44.8 | 4.73x | 60.3 | 1.35x |
| pre-128-8k | 128 | 8192 | 407.5 | 73.8 | 5.52x | 74.9 | 1.01x |
| pre-512-8k | 512 | 8192 | 1561.5 | 220.7 | 7.08x | 163.0 | 0.74x |
| pre-512-16k | 512 | 16384 | 3098.3 | 416.2 | 7.44x | 280.8 | 0.67x |
| pre-1024-16k | 1024 | 16384 | 6199.4 | 788.0 | 7.87x | 517.9 | 0.66x |

## 与 roofline 的关系

- pre-1024-16k：F=137.44 GFLOP，788 µs → 174 TFLOPS，MFU 46%（C2 为 5.9%）。
- 条件 roofline 地板 364 µs（cube 限制）→ 仍有 2.16x。
- msprof（prof10，C10 路径）：cube 46.4%、MTE1 55.3%、MTE2 34.4%、fixpipe 27.6%、AIV vec 45.2%；
  瓶颈已从「epilogue 标量」转为「K 的 L1→L0B 搬运 + 未完全重叠」。

## 已知限制

- `NUM_BLOCKS = 28` 绑定 950PR 28 AIC；换芯片需改。
- 要求 `n % 512 == 0`、`m % mchunks == 0`（mchunks = min(m,32)，m 为 2 的幂时成立）。
- 未融合 topk；仍写全量 `[m,n]` logits。
