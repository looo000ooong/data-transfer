# 第 36 轮：score 跳过不可见 causal tile + topk 扫描收窄（P2 0.56→0.74，P3 0.48→0.63）

本轮按 `/home/w00933195/todo.md` 做了三件事：

1. score 按可见长度跳过整块不可见的 `(b, kt, mc)` 任务（主攻 P2/P3）。
2. topk 把 max/直方图/compaction 的扫描范围从整行缩到 `ceil(cl/64)`，只 mask 边界向量。
3. 修复 `indexer_fwd_v41_topk_batched(..., apply_mask=False)` 把补齐列当全可见的边界 bug。

过程中还发现并修复了一个**既有的正确性 bug**：topk 完整路径在 `cl < k` 时
（P2/P3 有大量这类行）`cp-k` 为负、uint16 回绕，输出错误且不确定。详见第 4 节。

## 1. score：跳过整块不可见的 causal tile

### 做法

`_score_kernel_big` 增加编译期 `use_vis` 和 `vis`（每行可见长度）输入。任务分解仍是
`(b, kt, mc)`；进入 body 前用该任务**最后一行**的可见长度判断：

```python
run = vis[b*m + mc*gpc*qg + gpc*qg - 1] > kt*blk_n
if run: <原 body：K load + gemm + epilogue>
```

causal prefill 的 `cl` 随行号单调不减、decode 恒定，所以最后一行就是任务内最大值。
`use_vis` 是编译期开关：`n<=BLK_N_BIG`（P1）和 decode 仍走无 skip 的 dense 代码，
不会因代码膨胀变慢。首版 A/B 另用 `causal_r` 直接按 `(i+1)//r` 算，作为独立对照；
两者墙钟与结果一致，最终交付用通用 `vis`（便于后续接任意 lengths）。

### A/B（score-only，中位 µs）

| case | dense | causal/vis | 变化 |
|---|---|---|---|
| P2 | 257.6 | 166.9 | −35.2% |
| P3 | 534.3 | 346.0 | −35.2% |

可见区（`j < cl`）与 dense 逐元素 maxdiff = 0；跳过的 tile 全是 `j >= cl`。

### 实际 GEMM 数与 pipe 分解（msprof op，28 AIC 每块平均，µs）

| case | 任务数(执行/总) | aic | cube | mte1 | mte2 | fixpipe | aiv | vec |
|---|---|---|---|---|---|---|---|---|
| P2 dense | 512/512 | 241.3 | 181.6 | 124.5 | 115.8 | 212.2 | 241.5 | 170.0 |
| P2 causal | 320/512 | 152.1 | 113.5 | 77.6 | 78.0 | 132.6 | 152.3 | 106.3 |
| P3 dense | 2048/2048 | 516.5 | 363.1 | 249.2 | 247.6 | 409.3 | 516.9 | 340.0 |
| P3 causal | 1280/2048 | 326.7 | 227.0 | 155.7 | 170.1 | 255.3 | 327.1 | 212.3 |

跳过比例 37.5%（kt=0/1/2/3 分别跳过 0/32/64/96 个 mc，共 192/512）。
墙钟降幅（35%）与 GEMM 降幅一致，没有出现核间尾波吃掉收益。

**关键观察**：skip 之后 AIC 的瓶颈从 cube 变成 **fixpipe**（P2 132.6 vs 113.5，
P3 255.3 vs 227.0）。下一轮 score 优化应转向 epilogue 与下一 K tile gemm 的重叠。

## 2. topk：扫描范围缩到 ceil(cl/64)

### 做法

整行 GM→UB copy 保留。`n<=32768` 时：

- 新增 `nvec = ceil(cl/64)`；max/直方图/compaction 的内层循环上界改为
  `min(ch//64, nvec - ci*(ch//64))`（n=2048 时只扫 `nvec` 个向量，不再扫满 2048）。
- mask 只处理含 `cl` 边界的那个 64-lane 向量；之后的向量根本不会被扫描。
- 直方图现在只统计被扫描的向量，最后一向量里 `>=cl` 的 `-inf` 仍在 bin0，
  所以 rank 阈值从 `n-k` 改为 `nvec*64-k`（这一步是正确性关键）。

`scan` 是编译期开关：只对 `S>1 且 n>=2048`（P2/P3）编译；P1、decode 保持原内核，
避免 p34 那种“大 shape 分支拖慢小 shape”的代码膨胀。

### A/B（topk 单算子，中位 µs）

| case | 整行扫描 | 64-lane 上界 | 变化 |
|---|---|---|---|
| P2 | 145.6 | 135.0 | −7.3% |
| P3 | 276.7 | 258.8 | −6.5% |
| P1 (scan=False) | 10.6 | 10.1 | 持平 |

### 正确性矩阵（n=2048，k=512，scan=True）

`cl = 0,1,2,63,64,65,127,128,129,255,256,257,448,449,511,512,513,1023,2047,2048`
全部 0 错行（索引集合与值均与 torch 参考一致）。P2（4096 行）、P3（8192 行）
同样 0 错行。n=32768 的 decode（cl=32768）0 错行。

## 3. 补齐列 bug

`indexer_fwd_v41_topk[_batched](..., apply_mask=False)` 之前给 topk 传 `cl=None`，
把补齐到 tile 的列也当可见；有效分数为负时零分补齐列可能被选中（idx >= C）。
现在**总是**把逻辑长度传给 topk（`compress_lens` / `lengths`），与 `apply_mask` 无关。

复现（C=513，n 补齐到 1024，K=512，w 全负）：

```
apply_mask=False: nvalid=995 max_idx=175 padded_selected=0
apply_mask=True : nvalid=995 max_idx=175 padded_selected=0
```

`padded_selected=0`，索引全部 < 513。

## 4. 发现并修复：topk 在 cl < k 时错误且不确定（既有 bug）

P2/P3 的 prefill 有大量 `cl < k` 的行（P2 前 ~1024 行、P3 每 batch 前 ~448 行）。
原完整路径在 `cp = round_up(cnt,64) < k` 时计算 `nk = uint16(cp - k)`，结果为负、
uint16 回绕成巨大值，细化与输出 compaction 失效。表现为：

- `cl=2` 输出 `[1,0]` 且 index0 的值是 `-inf`；
- 同一输入两次运行结果不同（base1 vs base2 在 P2 上 650/4096 行不同）。

修复方式即本轮的 `scan` 变体：

- 把 `cl <= k` 的恒等路径从 `n<=1024` 扩到 `n<=32768`（直接输出 `0..cl-1` + `-1/-inf`）；
- 完整路径的 rank 阈值改为 `nvec*64-k`（见第 2 节）。

修复后 P2/P3 与参考实现 0 错行，且多次运行一致。

**仍未覆盖**：`scan=False` 且 `n>1024` 且 `cl<k` 的组合（P1–P8 不会出现：
decode 的 `cl=n`，P1 的 `n=512`）。若后续有该组合，需要把恒等路径也编进 lean 内核。

## 5. 全量 P1–P8（amortized µs，base / ours / ratio）

| case | base | p35 | 本轮 | ratio |
|---|---|---|---|---|
| P1 | 21.3 | 25.6 | 28.4–30.3 | 0.70–0.75 |
| P2 | 216.8 | 387.8 | 293.5 | **0.74** |
| P3 | 396.7 | 821.8 | 632.6 | **0.63** |
| P4 | 18.2–21.1 | 27.2 | 22.7–23.5 | 0.77–0.93 |
| P5 | 18.9–24.7 | 25.5 | 25.5–27.5 | 0.74–0.90 |
| P6 | 20.8–28.0 | 24.8 | 24.2–34.2 | 0.61–1.16 |
| P7 | 20.0–22.1 | 26.0 | 23.1–23.3 | 0.86–0.96 |
| P8 | 19.5–19.7 | 26.7 | 22.3–22.7 | 0.86–0.89 |

P1 与 p35 在摊销口径下 A/B 为 24.4 vs 25.0µs（噪声级）；P6 单次跑动较大，
取两次的中位约 0.87。P2/P3 是确定性的大幅收益。

## 6. 原始数据与脚本

- `bench/bench_spec.py`、`bench/diag_p8.py`、`bench/final_check.py`、
  `bench/test_complete.py`、`bench/test_batched.py`、`bench/test_padbug.py`
- `bench/probe_causal.py`、`bench/probe_scorevis.py`、`bench/probe_topk2.py`、`bench/prof_one.py`
- `bench/raw/bench_p36.txt`（两次 P1–P8 原始计时）
- `bench/raw/diag_p36.txt`（score/mask/topk 分解）
- `bench/raw/profile_p2p3.txt`（msprof op 的 Cube/Fixpipe/MTE2）
- `bench/raw/correctness_p36.txt`、`bench/raw/batched_pad_p36.txt`

## 7. 下一轮建议

1. **score epilogue / fixpipe 重叠**：skip 后 fixpipe 成为 AIC 瓶颈（P2 132.6 vs cube 113.5）。
2. **topk 行间双缓冲**：P2/P3 topk 仍 135/259µs，copy-only 占 42/67µs。
3. **负分数行**：`max<0` 时 `s=127/max` 为负、直方图反序，top-k 顺序错误
   （本轮 padding 测试中 `nvalid=995` 而非 1024 即此问题）。真实 harness 的
   score=relu·正权重，未触发；建议下一轮用 `(x-min)*127/(max-min)` 修掉。
4. **score + topk 融合**：仍是大工程，暂缓。
