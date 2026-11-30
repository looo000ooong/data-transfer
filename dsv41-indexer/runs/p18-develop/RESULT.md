# 节点结果：score+topk 融合尝试（未采用）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p18-develop
- node: develop
- operation: implement
- task: 对话内（融合，用户要求两个 AIV 都用上）
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T16:40:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 实现

`fused.py`：行组外层（每 block 独占 query 组、K 内层），每组装完 score 后立刻做该组 topk。
两个 AIV 都用上：score epilogue 用 dual_copy N-split；topk 用 dual_copy 按行 M-split 加载
（`a_ub (rq,n)`，每个 AIV 一行）。输出也 dual_copy M-split。cap=2048。

## 结果（pre-1024-16k，正确性全部 vdiff 6.1e-5 / gdiff 0 / 升序 True）

| 版本 | µs | 说明 |
| --- | --- | --- |
| 非融合 C9（score 503 + topk 322） | **821** | 交付版 |
| group-outer score 单项 | 665 | K 重读 + 丢 2 组 ping-pong，比 K-outer 503 慢 162 |
| fused（naive） | 954 | topk 全串在 score 后 |
| fused（topk 内部 PIPE_V） | 944 | 无改善 |
| fused（score→topk 收窄为 PIPE_MTE3） | 946 | 无改善 |
| fused（软件流水：topk(prev) 放在 score(cur) 前） | 930 | 略好，仍慢于 821 |

## 结论

- 融合 kernel **正确、两 AIV 都用上**，但**一律比非融合慢**。
- 原因：行组外层（topk 需要整行先算完）使 score 从 503 涨到 665（K 重读靠 L2 兜不全 + 丢 ping-pong）；
  而 topk(322) 与 cube 的重叠没有真正发生（930≈665+265），TileLang 在循环体边界做了全 pipe 同步。
- 要真重叠需手写跨核 flag（CANN 的 CrossCoreSetFlag 双缓冲流水），是大工程，且理论上限也只有
  max(AIC 665, AIV 662)=665（1.29x CANN），仍落后 CANN。
- **交付版保持 C9（821µs，1.59x CANN）。融合不采用。**

## 追加：按用户提示让 autopipeline 去叠 CV（仍失败）

用户指出 autopipeline 对 CV 并行有成熟优化（score kernel 本身 aic/aiv 同时 494 就是证据）。
据此又试了 4 种结构，全部有 `cross-iteration flag MTE2->MTE3 / MTE3->MTE2: the synchronization ring is malformed` 警告：

| 结构 | pre-1024-16k | 说明 |
| --- | --- | --- |
| group T.Persistent + kt T.Pipelined + topk(prev) 前置 | 930 | 最好，仍 > 821 |
| group T.Pipelined(2) + kt T.Pipelined(2)（嵌套） | 948 | 嵌套 pipeline，ring 坏 |
| group T.Pipelined(2) + kt T.serial | 1300 | K 载入没流水 |
| 拍平 (group,kt) 成单个 T.Pipelined(3)，topk 在末 kt | 1313 | `if li==0` 破坏 K 流水 |

**根因（有警告佐证）**：score→GM→topk 的 **GM 往返**（epilogue 写 o，topk 读 o）跨迭代，
autopipeline 的 MTE2/MTE3 同步环无法成立（malformed ring），所以 cube 与 topk 无法叠。
更深层：epilogue 是 **N-split**（每个 AIV 拿一半列），而 topk 要**整行**，只能经 GM 汇合 →
长延迟依赖，pipeline 藏不住。CANN 用显式跨核 flag + trunk 缓冲处理这个汇合。

**下一步设想（未做）**：把 epilogue 改成 **M-split**（每个 AIV 拿 qg/2 行 = 1 个 query 的全部列），
score 直接写进 UB 的 `score_ub (qg/2, n)`，topk 从 UB 读整行 → 去掉 GM 往返，两 AIV 仍都用上。
这样 autopipeline 才有机会把 topk 和下一组 gemm 叠起来。代价：M-split epilogue 需验证 bank 冲突。

## 追加：简单算子穿刺（用户建议）——机制成立

最小探针（score 结构 + 从 GM 读回的重 vector 块，heavy 控制大小）：

| 探针 | pre-1024-16k | 结论 |
| --- | --- | --- |
| 纯 score | 615–665 | cube 主导 |
| + GM 读回 + 重 vector heavy=8 / 32 | 681 / 889 | 重叠成立（vector 藏在 cube 空窗，超出才暴露） |
| + 多 pass(16) + 标量往返 | 887–900 | 不破坏 |
| + dual_copy GM 加载/输出 | 854–862 | 不破坏 |
| + chistv2 | 782(vs736) | 不破坏 |
| **真实融合去掉 topk 体** | **707** | 结构 OK，且优于 C9 821 |
| **真实融合含 topk** | **930** | topk 322 只藏 99，暴露 223 |

**关键结论**：autopipeline 能叠 cube 和「GM 往返 + 多 pass + 重 op」的大 vector 块；融合结构本身
（去 topk 体）只要 707µs < C9 821。**只要把 topk 的暴露 223 压到 ~0，融合 → ~707µs（1.37x CANN），
优于 C9 的 1.59x。** 下一步调 topk 隐藏（组边界同步 / a_ub 加载 barrier / 缓冲挤占）。

## 追加：二分定位 topk 暴露来源（截断法）

在融合 kernel 里逐个截断 topk 的 pass（keep N = 保留前 N 个 pass），pre-1024-16k：

| keep | 加入 | µs | 增量 |
| --- | --- | --- | --- |
| 0 | 无 topk pass | 708.6 | — |
| 1 | +max | 724.0 | +15 |
| 2 | +hist | 739.2 | +15 |
| 3 | +bin search | 726.0 | ~0 |
| **4** | **+compact** | **904.4** | **+178** |
| 5 | +refine | 941.7 | +37 |
| 6 | +output | 977.6 | +36 |

**元凶 = compact pass（+178µs）**。把 compact 的 running offset 换成固定基址（去串行依赖）只快 9µs（895），
所以 **不是串行依赖，是 2 次全行 `vscatter`（value + index，各扫 16384 元素）的吞吐本身**。
这也解释了 standalone topk 里 compact 占大头（178/322）。

## 结论与下一步

- 融合结构 OK（去 topk 体 707 < C9 821）；只要把 compact 的 178 压下来或藏进 cube，融合就能到 ~730–780（1.4x+）。
- compact 的 2 次全行 vscatter 是硬成本。可能的降法：
  1. compact 只 scatter index（1 次），value 用 a_ub[index] gather 回（省一次全行 scatter）；
  2. 或 radix（无 compact），但最终输出仍要一次全行 scatter，未必更省；
  3. 关键是让这 178 与 cube 重叠——目前没叠上，需查 vscatter 是否阻塞 vector 流水。

## 追加：compact 的 PIPE_ALL 不是主因

把 fused_t4（keep4，含 compact）的 barrier 全换 PIPE_V：整版 fused_v 之前只从 954→944（省 10µs），
说明 **compact 的 178µs 暴露不是 barrier 卡 cube**，而是 2 次全行 `vscatter` 本身在 vector 上就慢、
且不与 cube 重叠（keep3 的 max/hist 能藏，keep4 的 scatter 藏不住）。

## 最终判定（融合）

- 机制成立（探针 + 去 topk 体 707 证明 autopipeline 能叠 cube 与 GM 往返的大 vector 块）。
- 但 topk 的 **compact（2 次全行 vscatter）≈178µs 不与 cube 重叠**，使融合 930–977 > C9 821。
- 要融合赢，必须把 compact 的 178 压下来（1 次 scatter + gather 回 value，或换算法）或让它与 cube 重叠；
  当前 TileLang 下没做到。
- **交付版仍为 C9（821µs，1.59x CANN）。**
