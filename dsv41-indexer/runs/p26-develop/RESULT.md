# 节点结果：自动流水（拍平）验证——失败，score 必须保持嵌套

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p26-develop
- node: develop
- operation: experiment
- task: 对话内（用户问能否用自动排流水简化 topk 交错，而非手写）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T12:45:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

用户问：topk 与 score 的 C/V 重叠能否靠 TileLang 自动流水（z3 模调度）实现，而非手写
cross-core flag。本节点用「把 (group, kt) 拍平成单个 `T.Pipelined` 循环、topk 在每组最后一个
kt 触发」做最小验证。

## 背景：z3 调度器**能**重叠 C/V

`ascend/transform/z3_scheduler.py` 是模调度器，任务带资源标记（Cube=8 / Vector=16 / Fixpipe=32
等），不同资源可跨迭代重叠。这解释了融合 kernel 现在 aic 590 ≈ aiv 601 ≈ 墙 613（墙=max，C/V 已并行）。

## 实测（m1024 n16384，µs）

| 结构 | score-only | 融合(score+topk) |
| --- | --- | --- |
| 嵌套（Persistent + 内层 Pipelined(kt)） | **513** | 613 |
| 拍平 `Pipelined(nit*nt)` + topk@kt==nt-1 | **760.9** | 838.3 |
| 拍平 + 去掉 q/w 的 kt==0 守卫 | — | 824.8 |

- **拍平本身把 score 拖慢 248µs**（760.9 vs 513）：`gi=i//nt, kt=i%nt` 的标量 + `if g<nrt` /
  `if kt==...` 条件打断了内层 K 预取双缓冲流水。
- 融合拍平 838（更差）：z3 把 topk 当成一个 113µs 的整块 Vector 任务，**没有**和下一组 cube 重叠。
- 去掉 q/w 守卫只从 838→824，说明不是守卫，是拍平 + 整块 topk 的结构问题。

## 结论

- **score 必须保持嵌套 kt 循环**（拍平必慢 248µs）。因此不能靠「拍平 + 自动流水」让 topk 与 cube 重叠。
- 自动流水能把**小任务**（K 拷贝 vs cube）重叠，但吃不下**整块、有状态、多 pass 的 topk**。
- 要让自动流水接管，唯一可行形态：**保留嵌套 kt 循环，把 topk 拆成 per-kt 小任务塞进 kt 循环**，
  且做「跨组 pass 流水」：kt 循环里同时跑 pass1(g-1)、pass2(g-2)、pass3(g-3) 的列块。
  - 代价：topk 3 个 pass 各读一遍 o（GM），mte2 从 1 遍变 3 遍（~120µs），可能反噬。
  - 这是大重写、收益不确定（CANN 用增量 top-k 只读一遍）。

## 决定

- 拍平/自动流水方向失败，不采用。保留 C10（611µs）。
- 唯一剩余：嵌套 kt 循环 + 跨组 pass 流水（3-deep），大重写、mte2 反噬风险。
