# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p8-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p7-roofline/RESULT.md
- created_at: 2026-11-26T12:30:00+08:00
- performance_required: true
- diagnostics_required: true
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

按 p7 的归因落实优化，逼近 roofline 地板：
1. epilogue 从 `T.SimtVF` 标量归约改为 `T.SimdVF` + `T.simd.vrelu/vmul/vadd`（vf_ratio 0 → 真 vector）。
2. mask kernel 改为按行、`cl[row] >= n` 早退、整块 `vsts` 写 -inf，去掉逐元素 div/mod。

完成条件：全部必选 case 精度通过；pre-1024-16k 与 pre-512-16k 显著低于 C2（目标 ≤1.5 ms / ≤0.8 ms）；
重新采集 msprof，确认 vector pipe 不再是 SIMT VF 主导。
不包含：K 复用（#3）、AIC/AIV 跨 tile 流水（#4）、融合 topk。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 瓶颈归因 | runs/p7-roofline/RESULT.md |
| 2 | 当前候选 C2 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 3 | 正确性参考 | runs/p1-baseline/reference.py |
| 4 | 性能分母 | runs/p5-baseline-cann/BASELINE.md |
| 5 | simd API | /home/w00933195/tilelang/tilelang/ascend/language/simd.py |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | runs/p8-develop/variant_c4.py | 编译 + 小 case 精度 |
| 2 | 全量 12 case | 精度 + 性能 |
| 3 | msprof op | vf_ratio 上升、SIMT VF 下降 |

## 权限与预算

卡 3 计时，卡 0 msprof；可修改 worktree 与 runs/p8-develop/**；≤6 次编译。
