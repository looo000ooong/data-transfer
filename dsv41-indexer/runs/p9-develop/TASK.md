# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p9-develop
- node: develop
- operation: implement-and-validate
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-develop/SKILL.md
- parent_run: runs/p8-develop/RESULT.md
- created_at: 2026-11-26T15:30:00+08:00
- performance_required: true
- diagnostics_required: true
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

p8 结论：cube 46.4%、MTE1 55.3%，都是 cube 侧问题。本任务只优化这两项：
1. **M=128 的 GEMM**：block_Q=4 个 query 行堆叠成一个 gemm（M=4*32=128），
   把 cube 的 M=32 低效（只用 1/4 tile 行）提上来。
2. **K 常驻 L0B**：blk_n=256 时 K tile = 64KB，正好放进 L0B，逐 gemm 的
   L1→L0B 搬运降到每单元一次。

不动 topk、不动 mask 语义、不改 host 接口。

完成条件：全部必选 case 精度通过；pre-1024-16k 明显低于 788 µs（目标 ≤600 µs）；
msprof 显示 cube 占用上升、MTE1 明显下降。

## 输入

| 顺序 | 用途 | 路径 |
| --- | --- | --- |
| 1 | 瓶颈归因 | runs/p8-develop/RESULT.md |
| 2 | 当前候选 C4 | repos/operator/examples/indexer/indexer_fwd_v41.py |
| 3 | 正确性参考 | runs/p1-baseline/reference.py |
| 4 | 性能分母 | runs/p5-baseline-cann/BASELINE.md |

## 执行方式

| 步骤 | 入口 | 预期 |
| --- | --- | --- |
| 1 | runs/p9-develop/variant_c13.py | 编译 + 精度 |
| 2 | 全量 12 case | 精度 + 性能 |
| 3 | msprof op | cube 上升、MTE1 下降 |

## 权限与预算

卡 3 计时，卡 0 msprof；可修改 worktree 与 runs/p9-develop/**；≤6 次编译。
