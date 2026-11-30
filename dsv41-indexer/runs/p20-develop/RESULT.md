# 节点结果：topk 进一步削减（方向 A，未采用）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p20-develop
- node: develop
- operation: experiment
- task: 对话内（用户要求按 harness 尝试 topk 减半）
- record_revision: 1
- status: completed
- updated_at: 2026-11-30T09:00:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 目的

C10 的 topk 占 111 µs（大 shape）。先量清各 pass 的真实占比，再判断能否减半。

## topk pass 拆解（1024×16384，截断法，累计 µs）

| 到该 pass 为止 | µs | 增量 |
| --- | --- | --- |
| base（整行 copy + dummy 输出 + launch） | 28.2 | — |
| + pass1 max | 44.9 | +16.7 |
| + pass2 histogram | 79.4 | **+34.5** |
| + level-1 bin search | 83.8 | +4.4 |
| + pass3 compact | 110.3 | **+26.5** |
| + 3 级 refinement | 117.0 | +6.7 |
| + output compaction | 133.2 | +16.2 |

（dummy 输出约 13 µs，真实 full ≈ 120。）

## 尝试

`topk_lean3`：① 索引全程 int32 直散（省 compact 的 vcvt + 末尾 float→int 转换）；② 去掉 histogram/refinement 里冗余的 `vmin(127)` clamp（x*s ≤ 127 由构造保证，ROUND_Z 截断安全）。

| 版本 | 1024×16384 | 512×16384 | 16×4096 | 正确性 |
| --- | --- | --- | --- | --- |
| lean2（C10） | 116.5 | 66.6 | 13.8 | 全绿 |
| lean3 | **115.0** | **65.6** | 14.2 | 全绿 |

## 结论

- 只快 ~1.5 µs（1.3%），**在噪声量级**。说明 histogram/compact 是**访存/延迟受限**，不是指令数受限——去掉 2 个 op 只省 1.5 µs。
- 减半不可行：三遍全行扫描（max+hist+compact）是算法必需（scale 依赖 max，lo 依赖 hist）。
- CANN 的 topk ~45 µs 是因为它**融合进 score 的 K 循环做增量 top-k**，不是独立 kernel；独立 kernel 的地板就是 ~115 µs。
- **不采用 lean3**（收益低于噪声，且引入 int scatter 的新风险）。保留 C10。
