# 节点结果：AIV 深流水（方向 B，未采用）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p21-develop
- node: develop
- operation: experiment
- task: 对话内（用户要求把 V 核完全掩盖在 C 核+fixpipe 下）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T09:05:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 背景：C10 score 的消融（固定 shape，q 双缓冲，stages=2）

| 变体 | µs | 解读 |
| --- | --- | --- |
| full | 488 | |
| cubeonly | 410 | cube + K/q 地板 |
| novec（去 epilogue） | 470 | fixpipe+写回贡献 60 |
| nofix（去 fixpipe） | 413 | 编译器把 stale-lg 的 epilogue 提到循环外，**该消融无效** |
| nowrite（去 GM 写） | 703 | 结果变死代码，调度异常，**该消融无效** |

结论：cube 410 是地板；fixpipe+写回暴露 60 µs、vector 暴露 18 µs，合计 ~78 µs。

## 尝试：3-deep lg/ob 环形缓冲

2 个 L0C 累加器（2×128KB 塞满 L0C）只给 vector 1 个迭代余量。用 `lg[(gi%3)]` 环形缓冲（3×64KB=192KB，UB 内）试图给 vector 2 个迭代余量。

| 版本 | µs |
| --- | --- |
| C10（2 lg） | **488** |
| 3 lg 环 st2 | 562.9 |
| 3 lg 环 st3 | 585.9 |

**更差**：运行时 `gi % 3` 索引让编译器无法做缓冲依赖分析，流水被破坏。

## 其它已排除的 tile 形状（本节点复测）

| 形状 | µs | 原因 |
| --- | --- | --- |
| qg4 blk256（M=128,N=256） | 631–704 | half=128 → UB 行 stride 512B，SIMD epilogue 慢 1.8x |
| qg4 blk128（M=128,N=128，CANN 形状） | 1445–1582 | K/q 重读爆炸 + 512B stride |
| qg1 blk512 nacc4 | 626–642 | M=32 cube 效率低 + q 重读翻倍 |

## 结论

- **加缓冲路线不可行**：L0C 只够 2 个 128KB 累加器；缩 tile 换深缓冲会触发 512B 行 stride 的 epilogue 惩罚和 K/q 重读。
- 要把 78 µs 完全藏住，只剩 **手动 `T.ascend_cross_core_set/wait_flag` 双缓冲流水**（CANN 式）——需要绕开 `T.Pipelined` 的循环体边界全 pipe 同步，属于较大重写，且 p18 已证明 group-outer 融合的上限只有 665。
- 保留 C10（score 497 + topk 111 = 611 µs）。
