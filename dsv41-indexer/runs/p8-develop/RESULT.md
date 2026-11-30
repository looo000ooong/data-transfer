# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p8-develop
- node: develop
- task: runs/p8-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-26T15:15:00+08:00
- analysis_data: runs/p8-develop/ANALYSIS_DATA.md
- accuracy_status: passed
- performance_status: passed
- regression_cause: none
- candidate_manifest: runs/p8-develop/CANDIDATE.md
<!-- /harness-metadata -->

## 任务理解

按 p7 的归因做优化：epilogue 向量化 + mask 重写，然后继续逼近 roofline 地板。
允许改 worktree 源码，卡 3 计时、卡 0 msprof。

## 结果与证据

| 项目 | 判定 | 证据 |
| --- | --- | --- |
| 编译 | passed | 6 个变体全部编译通过（C4/C5/C6/C7/C10/C11/C12） |
| 精度 | passed | 12/12 + 3 masked，max_abs ≤ 6.1e-5 |
| 性能目标 | passed | pre-1024-16k 6199 → 788 µs（7.87x）；全部 12 case 均改善 |
| 采集完整性 | passed | prof10（C10 全指标）+ prof5/6/7/11 对比 |

## 迭代过程与每步收益（pre-1024-16k，µs）

| 版本 | 改动 | 时间 | 关键证据 |
| --- | --- | --- | --- |
| C2 | 基线 | 6199 | MFU 5.9%，AIV SIMT VF 88.9% |
| C4 | epilogue 改 SimdVF + mask 按行 | 3284 | vf_ratio 0→1，mask 1075→4 µs |
| C5 | 循环交换，K 常驻 L1 | 2058 | GM→L1 139MB→8.3MB/核 |
| C6 | `T.Pipelined(rows, 2)` | 2054 | 自动多缓冲未生效，无收益 |
| C7 | 手工 ping-pong 双缓冲 | 1386 | cube 26%→36%，AIC/AIV 开始重叠 |
| C8 | blk_n=256 + K 常驻 L0B | 1634 | 更差，弃用 |
| C10 | grid 32→28 + 细粒度分块 | **800** | 消除 2 波不均衡（理论 1.75x） |
| C11 | C10 + blk_n=256 + K 常驻 L0B | 964 | 大 m 更差，但 decode/小 m 更好 |
| C12 | C10 + K 分半常驻 L0B | 976 | 更差，弃用 |

最终交付 = C10（m>128）+ C11（m≤128）分派。

## 关键发现

1. **grid 不均衡是最大隐藏成本**：32 blocks 落在 28 个 AIC 上 = 2 波，第二波只有 4 核忙，
   有效利用率 32/56 = 57%。改成 28 blocks + 细粒度工作单元后一步拿到 1.7x。
2. **epilogue 必须是真 SIMD**：`T.SimtVF` 编成一线程一元素（vf_ratio=0），
   换成 `T.SimdVF` + `T.simd.vrelu/vmuls/vadd` 后 vector 时间降到 1/13。
3. **mask 在 cl==n 时应为 0 成本**：原实现 1075 µs 全浪费；按行 + 早退后 ~4 µs。
4. **K 复用要用循环交换**：外层 K tile、内层 query 行，GM→L1 从 139MB 降到 8.3MB/核。
5. **手工 ping-pong 有效，`T.Pipelined` 无效**：自动多缓冲对 L0C/UB 组合没有生效。
6. **L0B 常驻 K 只在窄 tile 下可行**：blk_n=256 才能塞进 L0B，但 tile 数翻倍抵消收益。

## 与 CANN 的关系（变化）

- decode 与 m ≤ 128 的 prefill：已超过 CANN（1.0–2.7x）。
- m ≥ 512 的 prefill：仍落后 1.35–1.5x（C2 时落后 12x）。
- 剩余差距的结构原因：CANN 融合 score+topk 只写 m×512；本实现仍写全量 m×n logits 再由 torch topk 消费。

## 剩余优化空间（未做）

| # | 改动 | 预期 | 依据 |
| --- | --- | --- | --- |
| 1 | K 分块常驻 L0B + M=128 GEMM（block_Q=4） | cube 46%→~85% | cube 583 µs vs 地板 364 µs |
| 2 | q 分组拷贝（q 以 (m*h,d) 传入） | MTE2 34%→~10% | 每行 8KB 拷贝的固定开销 ~0.4 µs |
| 3 | 融合 topk，不写全量 logits | 省 64MB 写 + 64MB 读 | 结构性 |
| 4 | 三缓冲（NBUF=3） | 进一步隐藏 fixpipe | fixpipe 27.6% |

当前 788 µs vs 地板 364 µs = 2.16x。

## 交付清单

| 产物 | 路径 |
| --- | --- |
| 候选源码 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 候选清单 | runs/p8-develop/CANDIDATE.md |
| 全量验证 | runs/p8-develop/final_validate.py |
| mask 验证 | runs/p8-develop/final_mask_check.py |
| 各变体 | runs/p8-develop/variant_c{4,5,6,7,8,9,10,11,12}.py |
| msprof | runs/p8-develop/prof{,5,6,7,10,11}/ |
| 采集说明 | runs/p8-develop/ANALYSIS_DATA.md |

## 作业、资源与预算

- 卡 3：全部计时与精度，已结束。
- 卡 0：msprof 5 次单 launch replay，均已退出。
- 未 commit；worktree 仍为 `codex/dsv41-indexer/operator`。
