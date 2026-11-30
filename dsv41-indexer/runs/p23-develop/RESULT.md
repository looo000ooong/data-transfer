# 节点结果：group-outer 双累加器 + qg=4 融合改法（未采用）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p23-develop
- node: develop
- operation: experiment
- task: 对话内（用户要求据此试 group-outer 双累加器 + qg=4）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T10:10:00+08:00
- accuracy_status: n/a
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

p22 定位到融合无收益的根因是 row-outer 的 score 代价（K 重读 + 单累加器丢乒乓）。
本节点验证「group-outer 双累加器 + qg=4」能否把 score 拉回、让融合成立。

## score-only 探针（`probe_gouter_dacc`，m=1024 n=16384，µs）

| 配置 | µs | 说明 |
| --- | --- | --- |
| K-outer（现交付 C10） | **497** | 基准 |
| group-outer qg2 blk512 nacc1 | 662.6 | 单累加器 |
| **group-outer qg2 blk512 nacc2** | **611.3** | 双累加器，最好 |
| group-outer qg4 blk512 nacc1 | 641.8 | qg=4 但单累加器 |
| group-outer qg4 blk256 nacc2 | 683.8 | qg=4 + 双累加器，但 512B stride 惩罚 |
| group-outer qg2 blk256 nacc2 | 664.5 | blk256 对照，确认 stride 惩罚 |

结论：双累加器确实把 group-outer 从 662.6 降到 **611.3**；但 **qg=4 无收益**（L0C 只能放 1 个 256KB 累加器，要双缓冲必须降 blk_n=256，撞 512B stride 惩罚）。

## 真实融合 kernel（`fused_dacc`）

把双累加器套进 `fused_fix`（kt 循环 2 路展开 + k_l1 进循环内）：

- **编译后 dyn_ubuf = 290016 B > 253952 B（UB 容量）**，launch 报 107000。
- 原因：融合 kernel 的 UB 基础占用 ~222KB（a_ub 整行 64KB + lg0 64KB + cv/cif 16KB + …），再加 lg1 64KB 就溢出。
- 要放下双累加器，必须把 a_ub 改成按 chunk 读（64KB→16KB，省 48KB），代价是 topk 从 1 次 GM 读变 3 次。

## 决定性判断：融合的上限就是非融合

- 非融合 C10 = score 497 + topk 114 = **611.3 µs**。
- 融合最好情况 = max(score 611.3, AIV epilogue 340 + topk 118 = 458) = **611.3 µs**（topk 完全被掩盖）。
- 即 **融合最好也只能打平 C10，不可能更快**。

所以即使解决 UB 把 fused_dacc 跑通，结果也不会优于 C10。融合路线在 TileLang 内对本题无解。

## 结论

- 「双累加器」有效（−51 µs），但 group-outer 的 K 重读把 score 钉在 611，已 ≥ 非融合总分。
- 「qg=4」无效（L0C/UB 约束 + 512B stride 惩罚）。
- **保留 C10（611 µs）**，不再投入融合。
