# 任务：p37-develop — topk 搬运收窄 / score 重叠 / 通用接口边界

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- project_id: dsv41-indexer
- run_id: p37-develop
- node: develop
- operation: implement-and-validate
- parent_candidate: runs/p36-develop/attempts/a2-topk-scan/CANDIDATE.py
- record_revision: 1
<!-- harness-metadata -->

## 来源

`todo/p37/README.md`（用户提供）。用 `todo/p37/probe.py` 跑 p36 控制组，A/B 分别测
topk 搬运与 score 流水，C 核对通用接口边界。

## 假设

- A：topk 每行只 copy 可见前缀 `ceil(cl/64)*64`，减少 GM→UB 搬运。
- B：同一 K tile 内先发两组 GEMM，再 drain，让 g+1 的 Cube 与 g 的 Fixpipe 重叠。
- C：apply_mask=False 应按逻辑宽度 C 可见；非单调 lengths 的剪枝应按组最大值；
  负分数行需要非负映射。

## 验收

- probe.py 的组件 P50/P90 与正确性。
- bench_spec 端到端（p36、候选、CANN 同批输入）。
- contract 三条全过（负分数若受后端限制，附最小变体与完整报错）。
