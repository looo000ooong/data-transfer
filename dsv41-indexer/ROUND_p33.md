# p33 轮次总结：mask 修复、B>1 批处理、接口完备性

日期：2026-12-01
交付文件：`dsv41-indexer/repos/operator/examples/indexer/indexer_fwd_v41.py`
（sha256 `298b78e628e75accf1e155659d1a5de06c5aba4bf17f29d22a94479e6274598f`）

## 1. 背景

- 目标不变：用 TileLang 在 Ascend 950PR 上实现 DeepSeek-V4.1 bf16 indexer
  （`score = Σ_h relu(q·k) · w` 后 top-k），语义对齐 CANN `LightningIndexerV2`。
- 本轮只做 **bf16 indexer**。`/home/w00933195/test.md` 只作为 **shape 参考**，
  不实现文档里 FP4/源层候选块等其它角色。
- 上一轮已经能跑通 P1–P8，但有三类问题：
  1. mask kernel 在 `n < tile(4096)` 时退化成逐元素标量写：P1 600µs、P2 11.4ms。
  2. 只支持 B=1。P5（B=16）只能逐 batch 调用，303µs。
  3. 输出契约不完整：无效槽填的是未初始化垃圾、没有 offset、K 不是 64 的倍数时尾部错。

## 2. baseline 变更（本轮固定口径）

**shape 来源从「ops-transformer 自选 shape」改为 `/home/w00933195/test.md` 的 P1–P8
性能代表 case。** 118 个 shape 是完整正确性矩阵，性能只看 P1–P8。

- `C = floor(L / r)`，`K = min(512, C)`
- prefill（S>1）：第 i 行可见 `floor((i+1)/r)` 个压缩位置（causal）
- decode（S=1）：可见全部 C 个位置
- 无效槽：index = -1，value = -inf
- `offset`：prefill = S，decode = 128（有效索引整体加 offset）

baseline 实现：`/home/w00933195/ops-transformer-920`（origin/9.2.0，commit 2239c7595）
源码构建的 custom opp（vendor `li920_transformer`，shadow 包 `/home/w00933195/li920_py`）。

- prefill：`mask_mode=3`（rightDownCausal）+ `cmp_ratio=r` + `cmp_residual_k=L%r`
- decode：`mask_mode=0`
- 计时：amortized（连发 N 次再 sync），排除 ~20–45µs dispatch 开销。

| case | B | S | L | r | C | K | 角色 |
|---|---|---|---|---|---|---|---|
| P1 | 1 | 512 | 512 | 2 | 256 | 256 | normal |
| P2 | 1 | 4096 | 4096 | 2 | 2048 | 512 | normal |
| P3 | 4 | 2048 | 2048 | 1 | 2048 | 512 | source |
| P4 | 1 | 1 | 2048 | 1 | 2048 | 512 | source |
| P5 | 16 | 1 | 4096 | 2 | 2048 | 512 | normal |
| P6 | 1 | 1 | 65536 | 2 | 32768 | 512 | normal |
| P7 | 1 | 1 | 32768 | 1 | 32768 | 512 | source |
| P8 | 1 | 1 | 32768 | 1 | 32768 | 512 | consumer |

## 3. 改动细节

### 3.1 mask kernel 重写

原实现对 `n < tile` 每个元素单独写一次全局内存。新实现：

1. 把整 tile 读入 UB；
2. `SimdVF` 内用 `vci` 生成 lane 下标，`vcmps(lane, off, "ge")` 生成 keep 掩码，
   `vsts(head_ub[a], -inf, keep)` 写无效段，其余整块 `vsts`；
3. 整 tile 写回，尾部整 tile 用预置的 -inf buffer `T.copy`。

调用：`_mask_kernel(min(n, 4096), NUM_BLOCKS)(logits, compress_lens)`。

效果（µs）：P1 600 → 44.2，P2 11968 → 517.7，P3 24402 → 1088.7。

### 3.2 B>1 批处理

- `_score_kernel_big` / `_score_kernel_small` 增加 `bsz` 编译参数，任务空间
  `bsz * nt * mchunks`；任务号拆成 `(b, kt, mc)`，q/w/o/k 全部按 batch 偏移。
- 新增 `indexer_fwd_v41_batched(q,k,w,lengths,apply_mask)` 与
  `indexer_fwd_v41_topk_batched(...,topk,apply_mask,offset)`。
- `C==0` 直接返回 `(B,S,0)`；内部把 C 补齐到 512 的倍数。
- 正确性：batched 与逐 batch 的 logits maxdiff = 0，top-k idx 完全一致。
- 效果：P5 303 → 27.7µs。

### 3.3 接口完备性

- **K 不是 64 的倍数**：`_topk_kernel` 增加 `kpad = ceil(k/64)*64` 编译参数；
  输出张量声明为 `(m, kpad)`，kernel 内按 kpad 分配/转换，最后
  `T.copy(ov_ub[0:k], out_val[row,0:k])` 只拷有效宽度，host 再切到 K。
- **C=0**：返回空 tensor，不 launch。
- **offset**：top-k 后 `torch.where(idx >= 0, idx + offset, idx)`。
- **无效槽 -1 / -inf**：移进 topk kernel，见 3.4。

### 3.4 无效槽填尾移入 topk kernel

host 侧 `masked_fill` 版本正确，但给 decode 增加 3 次小算子 launch（约 +25µs）。
改为 kernel 内完成：

- `_topk_kernel` 新增输入 `cl: T.Tensor((m,), "int32")`（每行可见长度）。
- 输出压缩完成后，用 `vci` 生成槽位下标、`vcmp(lane, cl[row], "ge")` 生成尾部掩码，
  `vsts` 写 `-1` / `-inf`。
- 正确性依据：保留项按 index 升序写出，有限项一定在所有 `-inf` 项之前，
  因此「槽位 >= 可见长度」就是无效段。
- `topk_tl(logits, k, cl=None)`：`cl=None` 时用缓存的「全可见」张量，避免额外 launch。

验证（新 `TILELANG_CACHE_DIR`，排除 kernel 缓存掩盖）：

- valid<K：`idx[:5]=[0,-1,-1,-1,-1]`，共 63 个 -1，`val[1]=-inf`。
- C=0：返回 `(1,1,0)`。
- K=511/512/256/100：尾部正确（511 → `[508,509,510]`）。
- offset=128：有效索引整体 +128（min=130）。

## 4. 性能（P1–P8，amortized，µs）

| case | baseline | ours | ratio (base/ours) |
|---|---|---|---|
| P1 | 21.0 | 47.4 | 0.44 |
| P2 | 217.7 | 504.2 | 0.43 |
| P3 | 396.7 | 1062.4 | 0.37 |
| P4 | 25.7 | 50.2 | 0.51 |
| P5 | 21.1 | 34.8 | 0.61 |
| P6 | 20.9 | 39.6 | 0.53 |
| P7 | 20.0 | 25.9 | 0.77 |
| P8 | 19.4 | 26.2 | 0.74 |

decode 类（P5–P8）从 host-fill 版本的 ~50µs 回到 26–40µs。

## 5. 结论与剩余差距

- P1–P8 的**功能完备性**已补齐：无效槽、offset、K%64、C=0、B>1 全部支持并验证。
- 性能仍落后 baseline（0.37–0.77x）。差距是**结构性**的，不是调参：
  - score 已接近 cube 地板（前序 p25/p27 结论）；
  - topk 是 score 之后独立的一遍（读 logits、直方图、压缩、写回）；
  - mask 又是独立的一遍；
  - CANN 是单 kernel score+topk 融合。
- 下一步若要反超，只能走融合/隐藏 topk（p22–p32 已证明：交织会打断 K 预取流水，
  自动流水吃不下整块 topk，跨 AIV 合并直方图被 TileLang 卡住）。

## 6. 复现

```bash
source /home/w00933195/env.sh
export PATH=/root/miniconda3/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=3
export TILELANG_CACHE_DIR=/tmp/p12/cache_p33   # 必须换新目录，否则命中旧 kernel 缓存

cd /tmp/p12
python bench_spec.py        # P1–P8 对比
python test_complete.py     # 完备性边界
python test_batched.py      # B>1 正确性
```

脚本：`/tmp/p12/bench_spec.py`、`test_complete.py`、`test_batched.py`。
