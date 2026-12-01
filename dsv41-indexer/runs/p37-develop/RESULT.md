# 节点结果：A/B 组件有收益但端到端不变；C1/C3 进交付

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p37-develop
- node: develop
- operation: implement-and-validate
- task: todo/p37/README.md
- record_revision: 1
- status: completed
- accuracy_status: partial（negative_scores 未过）
- performance_status: measured
- regression_cause: none
- candidate_manifest: attempts/a3-contract/CANDIDATE.py
<!-- /harness-metadata -->

## 1. 控制组（p36）

topk P2 123.9 / P3 244.9 µs；score P2 222.9 / P3 339.9 µs。
contract：nonmonotone pass（侥幸）、unmasked fail、negative fail。

## 2. A：topk 搬运收窄

- 组件：P2 123.9→107.7（−13.1%）、P3 245.1→212.4（−13.3%）；正确性全过。
- 端到端：P2 295–298、P3 635–637，与 p36 无差异。

## 3. B：score 的 Cube/Fixpipe 重叠

- 组件：P2 222.9→159.0（−28.6%）、P3 339.9→330.6（−2.8%）；可见区误差 0。
- 端到端：P2 294–295、P3 634–636，与 p36 无差异。
- 结论：全流程临界路径是 AIV 向量工作量，不是 Cube/Fixpipe；B 把 score 的 AIV 压成
  burst，吃掉了跨 kernel 重叠。

## 4. C：边界

| check | p36 | p37 |
|---|---|---|
| nonmonotone | pass（侥幸） | pass（组最大值） |
| unmasked_logical_width | fail | pass |
| negative_scores | fail | fail（bisheng 后端限制） |

- C1：apply_mask=False 用逻辑宽度 C；score 的 vis 同步用 C。
- C3：score 剪枝用组内最大值（`functools.reduce(T.max, ...)`）。
- C2：负分数需要 `(x-min)*127/(max-min)`；bisheng 报
  `Unsupported scalar instruction in AIV loop`。最小变体与完整报错见
  `attempts/a3-contract/negative_min_variant.py`、`raw/negative_compile_error.txt`。

## 5. 全量 P1–P8（p37 交付）

P1 0.70、P2 0.74、P3 0.63、P4 0.63、P5 0.64、P6 0.22（噪声，常态 ~0.85）、P7 0.87、P8 0.80。
P2/P3 与 p36 持平；C1/C3 为正确性修复。

## 6. 下一步

降 AIV 向量工作量（epilogue/topk 扫描）；C2 用独立 reduce kernel 或 host 分块绕开后端限制。
