# 交付说明

- contract: operator-harness/delivery@1
- project_id: dsv41-indexer
- final_candidate: C2（runs/p4-develop/CANDIDATE.md）
- environment: ubuntu162-ascend950pr r1，卡 3
- delivery_form: 本地可用 + 可复现报告（未 commit/push）

## 算子位置

```
/home/w00933195/harness-ws/.workspace/dsv41-indexer/repos/operator/examples/indexer/indexer_fwd_v41.py
```

这是 `/home/w00933195/tilelang` `origin/main`（562cbc7c）的独立 worktree，分支 `codex/dsv41-indexer/operator`。文件当前为**未跟踪**状态（`?? examples/indexer/`），没有 commit。

## 接口

```python
indexer_fwd_v41(q, k, weights, compress_lens, apply_mask=True) -> logits
# q: [m, 32, 128] bf16，调用方已完成 fp4 fake-quant
# k: [n, 128] bf16，同上
# weights: [m, 32] fp32 = weights_proj(x) * softmax_scale * 32**-0.5
# compress_lens: [m] int32（decode 可传 int）
# logits: [m, n] fp32，j >= compress_lens[i] 为 -inf
```

调用顺序（对齐 V4.1 `Indexer.forward`）：
1. host 端 `fp4_act_quant(q/k, block=32, inplace=True)`；
2. `indexer_fwd_v41(...)`；
3. torch 侧 candidate block / topk / sort。

## 复现

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
export TILELANG_CACHE_DIR=<run>/cache
cd /home/w00933195/harness-ws/.workspace/dsv41-indexer/runs/p2-port
/home/w00933195/tileops-venv/bin/python test_full.py
```

`test_full.py` 会跑 12 个必选 case 的精度、mask 和计时，参考实现在 `runs/p1-baseline/reference.py`。

## 结果（C5，runs/p9-develop）

- 精度：12/12，max_abs ≤ 6.1e-5；3 个 masked case 可见区误差同量级、masked 区全 -inf。
- 性能分母为 CANN `lightning_indexer`（ops-transformer，950 可跑），torch 仅作正确性参考：

| case | C2 | C5 | C2→C5 | CANN | CANN/C5 |
| --- | --- | --- | --- | --- | --- |
| dec-512 | 20.7 | 18.3 | 1.13x | 36.3 | 1.98x |
| dec-4k | 27.2 | 21.7 | 1.25x | 44.1 | 2.03x |
| dec-16k | 30.2 | 22.0 | 1.37x | 49.7 | 2.26x |
| dec-32k | 36.1 | 18.8 | 1.92x | 50.2 | 2.67x |
| dec-64k | 48.4 | 20.6 | 2.35x | 54.0 | 2.62x |
| pre-16-2k | 36.7 | 17.9 | 2.05x | 41.4 | 2.31x |
| pre-16-4k | 46.7 | 23.1 | 2.02x | 47.7 | 2.06x |
| pre-128-4k | 211.7 | 37.1 | 5.71x | 60.3 | 1.63x |
| pre-128-8k | 407.5 | 53.7 | 7.59x | 74.9 | 1.39x |
| pre-512-8k | 1561.5 | 159.3 | 9.80x | 163.0 | 1.02x |
| pre-512-16k | 3098.3 | 284.0 | 10.91x | 280.8 | 0.99x |
| pre-1024-16k | 6199.4 | 543.0 | 11.42x | 517.9 | 0.95x |

- MFU（pre-1024-16k）：5.9% → 67%；roofline 地板 364 µs，当前 543 µs（1.49x）。
- cube 忙时 382 µs ≈ 地板 364 µs（cube 侧已到 95%）；新瓶颈是 fixpipe（L0C→UB）71.3%。
- CANN metadata 61-97 µs，按 shape 缓存。

## 未验证/限制

- 仅 b=1；`NUM_BLOCKS=28` 绑定 950PR AIC 数。
- 未提交/推送；未在 `/home/w00933195/tilelang` 主工作树中出现。
- 未跑 `pre-2048-32k` 诊断 case。
- mask 为独立 pass（~4 µs @cl==n，未融合进 score）。
- 未融合 topk，仍写全量 `[m,n]` logits。
