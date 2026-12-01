# 节点结果：P1–P8 交付性能 0.37–0.77x → 0.49–0.87x

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p33-develop
- node: develop
- operation: implement-and-validate
- task: 对话内（用户「按 harness 尝试优化，8 个 shape 交付性能尽可能更好」）
- record_revision: 1
- status: completed
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: attempts/a3-scanbound/CANDIDATE.py
<!-- /harness-metadata -->

## 1. 起点与假设

起点 = p33 完备性版本（sha256 `298b78e6…`）。P1–P8 分解显示：P2/P3 的 score 本身
已超过 baseline 全流程，mask 与 topk 各占一大块；decode 类 mask 很小但 topk 固定开销明显。

按顺序验证三个假设：

### A1：topk 自带边界排除，删掉独立 mask pass —— 失败，但暴露真 bug

在 topk 的 max/hist/compact 三遍里按 `lane >= cl` 掩码。结果单 batch 路径出现
21/8192 行不确定输出。定位过程：

- 父版本（独立 mask）单/批完全一致且可重复；新版本不可重复 → 不是数值噪声。
- 固定 logits 后 `topk_tl` 仍不可重复 → 问题在 topk kernel。
- 根因 1：**masked `vsts` 在掩码全 false 时不确定**。p33 的无效槽填尾正是这种写法，
  即 all-valid 行（decode、cl>=K）本身就有潜在不确定输出。改为
  `vsel` + 无掩码 `vsts` 后确定。
- 根因 2：用 **1 元素缓冲** `cl_ub[0]` 做 `vld` + `vdupv` 取标量会读错
  （1 宽缓冲的 64 lane 载入未定义）。换成 64 宽缓冲后正确。

A1 的「删 mask」方向本身成立，但必须同时修上面两点。

### A2：mask 融进 topk（64 宽 cl 缓冲）—— 通过

- topk kernel 新增 64 宽 `clv_ub`；行载入 UB 后一次性把 `lane >= cl` 写成 `-inf`
  （`vsel` + 无掩码 `vsts` + `mem_bar("VST_VLD")`）。
- `indexer_fwd_v41_topk*` 在 `n <= 32768` 时不再调用 mask kernel；`n > 32768`
  仍走预 mask（流式 chunk 分支不扫描掩码）。
- 独立 `indexer_fwd_v41`（logits API）保持原语义，仍会 mask。

### A3：topk 只扫描可见 chunk —— 通过

- 每行先算 `cnt_ub[0] = ceil(cl / ch)`，三遍扫描的外层循环改为
  `T.serial(cnt_ub[0])`（运行时边界，refinement 已在用）。
- 越界部分本来就是 `-inf`，跳过不影响结果；prefill 平均少扫约一半。
- 同时 mask kernel 从 28 blocks 改为 56 blocks（AIV 数），mask 再降约 2x。

## 2. 精度

新 `TILELANG_CACHE_DIR` 下全部通过：

- `test_complete.py`：valid<K（63 个 -1、val=-inf）、C=0、K=511/512/256/100、offset=128。
- `test_batched.py`：B=2/4/16 的 logits maxdiff 0、topk idx 一致。
- 额外确定性检查：同一输入连跑 3 次输出完全一致（单 batch 与 batched 均验证）。
- all-valid（cl>=K）行不再出现随机 -1。

## 3. 性能（P1–P8，amortized µs）

| case | baseline | p33 起点 | 本轮 | ratio（base/ours） |
|---|---|---|---|---|
| P1 | 21.0 | 47.4 | 33.6 | 0.62 |
| P2 | 216.2 | 504.2 | 387.9 | 0.56 |
| P3 | 399.2 | 1062.4 | 819.7 | 0.49 |
| P4 | 17.6 | 50.2 | 22.7 | 0.77 |
| P5 | 18.9 | 34.8 | 25.6 | 0.74 |
| P6 | 19.7 | 39.6 | 24.1 | 0.82 |
| P7 | 20.7 | 25.9 | 23.8 | 0.87 |
| P8 | 19.6 | 26.2 | 23.6 | 0.83 |

分解（µs，score / topk / full）：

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

## 4. 结论与剩余差距

- 本轮把 P1–P8 从 0.37–0.77x 提到 **0.49–0.87x**；decode 类接近 baseline（0.74–0.87）。
- 剩余差距集中在 P2/P3：
  - score 249.6 / 525.1 µs vs 地板 182 / 363 µs（约 1.37x / 1.45x）。mchunks 扫描
    已近最优（m=4096,n=2048 最好 259，m=2048,n=2048 最好 139），blk_n=256/qg=1
    都更差。score 是结构性的（K 循环短、epilogue 掩盖不充分）。
  - topk 134.7 / 264.1 µs。已按可见长度减半；进一步只能靠与 score 融合（p22–p32
    已证明交织会打断 K 预取流水）。
- P1 的 topk 17.4 µs 对 n=256 仍偏高（固定开销），是下一个小优化点。

## 5. 文件

- 候选：`attempts/a3-scanbound/CANDIDATE.py`（= delivery/indexer_fwd_v41.py）
- 父版本：`attempts/a1-maskfree/PARENT.py`
- 脚本：`/tmp/p12/diag_p8.py`、`bench_spec.py`、`test_complete.py`、`test_batched.py`、
  `probe_a1{h,f,e}.py`、`probe_mask.py`、`probe_score_cfg.py`
