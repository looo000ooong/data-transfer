# 节点结果：大 shape 真正的瓶颈（msprof 拆解）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p16-analysis
- node: analysis
- operation: collect-only
- task: 对话内（识别大 shape 真瓶颈）
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T11:50:00+08:00
- accuracy_status: not_applicable
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## C8 score msprof（pre-1024-16k，wall 495 µs，28 AIC / 56 AIV，均值）

| pipe | busy µs | 占空 | 说明 |
| --- | --- | --- | --- |
| **fixpipe (L0C→UB)** | **404.9** | **85%** | **最高，真正瓶颈** |
| cube | 363.1 | 76% | 已到 378 TFLOPS 地板 |
| AIV vector | 340.4 | 71% | epilogue relu*w 归约 |
| aic mte1 | 249.0 | 52% | |
| aiv mte3 (UB→GM) | 121.9 | 26% | 写 logits |
| aiv mte2 (GM→UB) | 66.6 | 14% | |
| aiv scalar | 21.3 | 4% | |

## 结论：真正的瓶颈是 fixpipe，不是 cube

- **fixpipe 405 µs（85%）** 是最忙的 pipe。它搬的是「每个 head 的 q·k」= 32× logits 的 fp32
  数据（pre-1024-16k 约 2GB L0C→UB）。这是 head 维 fp32 归约的固有成本。
- cube 363 已到峰值地板，但只占 76%——它在等 fixpipe。
- AIV vector 340 µs 是 epilogue 的 op 数决定：32 head × (vld+vrelu+vmuls+vadd) ≈ 3.4e7 向量指令。

## 融合后的理论上限

融合后 AIV 还要做 topk（当前 279 µs @ 去 GM）：
- AIV 总 = epilogue 340 + topk 279 = **619 µs** → 反而成为瓶颈（> fixpipe 405）。
- 三个 pipe 完美重叠时墙钟 = max(fixpipe 405, cube 363, AIV 340+topk)。
- **要打到 ~405（硬件上限）需 topk < 65 µs；要超过 CANN 509 需 AIV < 509 即 topk < 169 µs。**

## 优化优先级（据此重排）

1. **topk 向量工作量 279 → <150**（radix + 256 宽 + 少遍/少 scatter）：这是融合后能否超 CANN 的关键。
2. **score 重叠 495 → ~405**：让 cube 藏在 fixpipe 下（fixpipe 是上限）。
3. 融合：把 topk 塞进 fixpipe/cube 的空窗（AIV 与 fixpipe/cube 是不同 pipe，可重叠）。
4. fixpipe 405 本身：除非降精度（bf16 会破 6e-5），否则是硬地板。

## 关键判断

- 大 shape 的硬地板是 **fixpipe ~405 µs**（fp32、32 head 归约），不是 cube。
- 想超 CANN（509），必须把 AIV 总量压到 <509，即 topk 压到 <169。
- 所以下一步应**先做 lean topk（radix/256 宽），把 279 压到 ~120-150**，再做 3-pipe 融合。

## 追加：radix 的指令账（为什么不能照搬 CANN）

逐元素向量指令数（64 宽/op）估算：

| 方案 | 每元素 op 数 | 说明 |
| --- | --- | --- |
| 我们（float 直方图+细化） | ~18 | 2 遍全量 + 候选细化；max 1 遍 |
| CANN 式 4 级 radix | ~26 | 4 遍全量，每级 vld+shr+cvt+2×chistv2(+cmp+and) |

**radix 指令数反而更多**（4 遍 vs 2 遍）。CANN 快的原因不是 radix 本身，而是：
1. **256 元素/次**（b8 直方图 256 宽，摊薄每 op 的 ~5.5 cycle 开销）；
2. **跨核流水**（cube/vector/topk 三 pipe 重叠）；
3. 单 kernel 无独立启动。

我们的 topk 实测 ~5.5 cycle/op（279µs / 84k op/core / 1.65GHz），是**每 op 固定开销**主导，
不是算法指令数。要降只能：
- 把 float 处理也做成 256 宽（但 b32 寄存器只有 64 lane，做不到）；
- 或减少 op 数（radix 反而增）；
- 或跨核重叠把 topk 藏进 fixpipe/cube 空窗（融合）。

**结论：lean topk 单靠换算法（radix）拿不到收益。** 真正能超 CANN 的只有
「融合 + 跨核三 pipe 重叠」，让 topk 的 279µs 藏进 fixpipe(405)/cube(363) 的空窗，
使墙钟逼近 fixpipe 地板 ~405。这是完整重写，不是换 topk 算法。

## 追加：pipeline 探索（pre-1024-16k score，µs）

| 方案 | 时间 | 结论 |
| --- | --- | --- |
| C8：2 组结构 + Pipelined num_stages=4 | **510** | 最优，5.6% |
| 2 组 + Pipelined + enable_offset | 763 | 更差 |
| 单组 + Pipelined num_stages=4 | ~700 | 结构退化（丢 2 组展开） |
| 单组 + 2-stage T.Stage(gemm/epi) | 651 | 更差 |
| 单组 + 3-stage T.Stage(gemm/fixpipe/epi) | 699 | 更差 |

结论：TileLang 的 auto-pipeline 对当前 score 结构上限就是 5.6%；enable_offset 和手工 T.Stage
都更差（单组结构本身退化 + staging 同步开销）。**没能提取出 cube/fixpipe/epilogue 三 pipe 重叠。**

## 最终判定（大 shape）

- 硬地板 fixpipe 405 µs；融合后 AIV(340+279)=619 是现实上限。
- 但 TileLang 无法让这三 pipe 重叠（探索已证），所以融合拿不到 619，只能接近 495+351。
- 要真正重叠需 CANN 的跨核 flag + 预取（TileLang 未暴露），属工具层限制。
- **C8 是当前工具能力下的最优交付。**

## 追加：分项拆解（同轮，ours/CANN <1 表示我们快）

| case | score | topk | e2e | CANN | score/CANN | e2e/CANN |
| --- | --- | --- | --- | --- | --- | --- |
| dec-512 | 17.5 | 14.9 | 26.0 | 44.8 | 0.39 | 0.58 |
| dec-4k | 17.8 | 18.6 | 29.9 | 47.9 | 0.37 | 0.63 |
| dec-16k | 18.0 | 29.0 | 40.7 | 49.2 | 0.36 | 0.83 |
| pre-512-16k | 269.5 | 189.9 | 456.1 | 279.5 | 0.96 | 1.63 |
| pre-1024-16k | 510.7 | 353.2 | 872.6 | 515.2 | 0.99 | 1.69 |

- 小 shape 我们快 = **score 比 CANN 快 2.5x**（CANN 固定开销），topk 小 → e2e 仍快。
- 大 shape score 追平（0.96-0.99），topk 大 → e2e 慢 1.6-1.7x。**差距=topk，与理论一致。**

## 追加：TileLang 能力（纠正之前的错误结论）

TileLang **确实暴露**了：
- `T.ascend_cross_core_set_flag / wait_flag`（跨核 flag）
- `T.ascend_set_flag / wait_flag`（pipe 级）
- `T.Task` / `T.PerCoreTask` / `T.Stage` + `T.Pipelined(enable_offset)`
（见 tilelang/ascend/language/sync.py、schedule_hint.py）

所以「工具层限制」的说法是错的。之前 T.Stage 失败是**用法/结构问题**（我把 2 组结构拆成单组，
丢了展开；且没给 T.Task 标记、没做 lg 双缓冲的异步 fixpipe），不是能力缺失。

## 追加：手动重排实验（Q2 直接验证）

mk_reorder.py 从 C8 生成变体：加 q_l1b/w_ubb 双缓冲，把 2 组结构改成「两组先都 gemm+fixpipe，
再分别 epilogue」，意图让 epi(组0) 与 gemm/fixpipe(组1) 重叠。

| 版本 | pre-1024-16k | pre-512-16k |
| --- | --- | --- |
| C8（auto 2组 Pipelined n=4） | **510** | **270** |
| score_reorder（手动重排双缓冲） | 558 | 270 |

结论：手动重排 558 比 auto 510 更差。auto-pipeline 已经完成了它能做的重叠：
- 串行下界 = fixpipe 405 + vector 340 = 745；实测 495~510，说明 **vector 已重叠掉约 240µs（74%）**，
  只剩 ~90µs 暴露。这不是「没重叠」，而是重叠已接近 auto 上限。
- 剩余 510→405 的 105µs 是 vector 未完全藏进 fixpipe，手动重排反而破坏 auto 调度。

**Q2 数据结论：autopipeline 确实在并行 vector 与 cube/fixpipe，且已重叠 74%；瓶颈是 fixpipe
吞吐（405µs 地板），不是「没用对流水」。** 要再快只能减少 fixpipe 搬运量或换算法。

## 追加：CANN 自身 msprof 拆解（pre-1024-16k，同卡同 shape）

用 `msprof op` 直接 profile CANN `lightning_indexer`（不是 torch 参考）：

| pipe | 我们 score | CANN 全算子(含 topk) |
| --- | --- | --- |
| aic_time | 493.7 | 469.9 |
| cube | 377.3 (76%) | 363.1 (77%) |
| **fixpipe** | **423.6 (86%)** | **224.3 (48%)** |
| aic mte2 | 126.0 (25%) | 362.4 (77%) |
| aiv_time | 493.9 | 479.9 |
| **aiv vec** | **340.4 (epi only)** | **300.1 (epi + topk)** |
| aiv mte2 | 66.6 | 127.4 |
| aiv mte3 | 121.9 | 115.2 |

关键发现（推翻「已到地板」的部分结论）：
1. **CANN 的 fixpipe 只有 224µs，我们 423µs（1.9x）**。两者搬同样 2.1GB（32 head logits）。
   CANN 用 `fixpipeParams.reluEn=true`（relu 在 fixpipe 免费做）、`dstStride=UB_BANK_DEPTH_STRIDE=512B`、
   `dualDstCtl=1`（M-split）、tile M=128(4q×32h)/S2=128。
2. **CANN 的 aiv vec 300µs 同时含 epilogue 和 topk**；我们 epilogue 单项就 340、topk 另 279。
   CANN epilogue 用 `WeightedAccum` = Relu + `MulAddDst`（FMA，1 条指令），且一次处理 2 个寄存器(128 元素)，
   并在 epilogue 末尾 `FloatX2ToSortableKey` 直接把 score 转成可排序 key（省 topk 一遍）。
3. 但 **cube 两者都是 363-377，已到峰值**；CANN 墙钟 480 = cube 363 + 117 未隐藏开销。

结论修正：**不是「已到算法地板」，而是 fixpipe 和 vector 各有 ~1.8-2x 效率差距**；但 cube 已到顶，
所以 score 最好也只能到 ~cube 地板 377-400（fixpipe 修好后）。

## 追加：本轮失败的优化尝试（都测了，都更差）

| 变体 | pre-1024-16k | pre-512-16k | 结论 |
| --- | --- | --- | --- |
| C8 基线 | **503** | **269** | |
| blk_n=256 | 914 | 467 | K 重载爆炸 |
| blk_n=128 | 1574 | 796 | 同上 |
| FMA epilogue（vaxpy+2 累加器） | 543 | 284 | 更差（vector 被 fixpipe 饿死，改 epi 无用） |
| lg 行 stride +64 浮点 padding | 524 | 275 | 更差 |
| lg 行 stride +128 padding | 525 | 277 | 更差 |

- vector 的 `aiv_vec_wait_ratio=0.995`：vector 几乎全程在等 fixpipe → 单独优化 epilogue 不会改墙钟。
- 修 fixpipe 的 padding/M-split 需要改 dual_copy 布局，padding 已证无效；M-split 需重构 epilogue。

## 追加：为什么大 shape 无法像小 shape 那样超过 CANN（数据结论）

CANN 单 kernel 的墙钟 = max(cube, vector) + 开销。实测 CANN：cube 363、vector 300（含 epi+topk），
两者重叠 → 墙钟 480。**CANN 的 vector(300) < cube(363)，所以 vector 完全藏在 cube 下。**

我们：cube 377、vector = epilogue 340 + topk 279 = **619 > cube**。
→ 我们是 **vector-bound**，墙钟 = 340 + topk ≈ 619（融合后）。

**要超过 CANN(480)，必须让 vector < cube(377)，即 epilogue + topk < 377。**
- epilogue 地板 = 340（4 条指令/64 元素：vld+vrelu+vmuls+vadd，已是最少；vaxpy 实测更慢）。
- 所以需 topk < 37µs —— 不可能。

CANN 能把 vector 压到 300 的原因（我们复刻不了）：
1. `reluEn` 在 fixpipe 里做 relu（TileLang dual_copy 不暴露）；
2. 真 FMA `MulAddDst`（TileLang vaxpy 实测更慢，非等价指令）；
3. 128 元素/次（2 寄存器）摊薄；
4. 256 宽 topk radix（b32 SIMD 只有 64 lane，做不到）。

**结论：大 shape 在 TileLang 现有原语下无法超过 CANN；现实最优是 vector-bound ≈ 340+topk。**
- topk 从 352 压到 ~200 → e2e ≈ 540（1.12x CANN）；
- 压到 ~150 → e2e ≈ 490（1.02x CANN，基本打平）。
- 小 shape 能超是因为 CANN 固定开销大、且 topk 小到能藏进 cube 空窗；大 shape 这个优势消失。

## 追加：融合可行性闸门测试（C9 之后）

1. **双 stream 并发**（score 后半 || topk 前半）：820→847（更差）。NPU 不在不同 stream 间并发调度 kernel，此路不通。
2. **group-outer score**（每 block 独占 query 组、K 内层）：pre-1024-16k **665µs**（vs K-outer 503），正确。
   K 重读靠 L2 兜不住 + 丢了 2 组 ping-pong，慢 32%。
3. **CANN 融合结构**（读 kernel_arch35.h）：`for bN2 → for gS1(行组) → for s2(K)`，
   **行组外层、K 内层**，每 s2 chunk 调一次 `ProcessTopK`（trunk running top-k 增量合并）；
   cube 与 vector 用 CrossCoreSetFlag 重叠；K 重读由 L2 承担（mte2 362µs 仍 < cube 363）。

**融合墙钟上限 = max(AIC, AIV)**：AIC 即使 665，AIV = epilogue 340 + topk 322 = 662 → **≈665µs（1.29x CANN）**。
- 要更低必须压 AIV：epilogue 340 与 topk 322 都在 vector 上串行，无法互相重叠。
- epilogue 340 是 ALU 吞吐（4 条指令/64 元素 × 5.37e8 / 56 AIV / 1.65GHz ≈ 363µs），
  且 TileLang 的 `vmadd/vmula` 语义是 `dst=dst*src0+src1`（dst 既是乘数又是加数），不是 `acc+=x*w`；
  `vaxpy` 实测更慢；无 fixpipe reluEn。故 340 不可降。
- topk 322 是 vector-bound（p17），radix 去 max 反而 op 数更多（p16 已析）。

**结论：融合可到 ~665µs（1.29x），需把 topk 体嵌入 score kernel 并按行组增量执行；
但 UB 预算紧张（score lg0+lg1=128KB + topk a_ub 64KB + cv/cif 64KB > 248KB），需复用缓冲。
收益 821→665（19%），但仍落后 CANN。**
