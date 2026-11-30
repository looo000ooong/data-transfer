# 节点结果 / 检查点

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p14-develop
- node: develop
- task: runs/p14-develop/TASK.md
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T09:50:00+08:00
- accuracy_status: pass
- performance_status: no_gain
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 结论

**两个 topk 微优化假设均无收益，已回退。** 结合 msprof，确认 topk 是**向量工作量受限**，
不是 GM/直方图调用次数受限；当前算法的向量工作已到该结构的实际下限。要再降必须换结构
（CANN 式 radix + 跨核融合），不是微调能解决。

## 实验（topk 单算子，µs，卡 3 中位数）

| 假设 | 实现 | pre-1024-16k | pre-512-16k | pre-128-8k | 精度 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 C7 | — | 352.9 | 192.5 | 48 | set_ok | — |
| H1 整行驻 UB | n≤16K 时 GM 只读 1 遍 | 351.3 | 199.9 | 50.4 | set_ok | **无收益**（MTE2 非瓶颈） |
| H2 直方图 256/批 | 4×64 uint8 打包 1 次 chistv2 | 352.9 | 196.4 | 53.8 | set_ok | **无收益**（chistv2 非瓶颈） |
| 回退后 | 与基线一致 | 352.9 | 195.0 | 52.4 | set_ok | 保留 C7 |

## 归因（msprof pre-1024-16k）

- vec 277 µs（75.6%）、MTE2 72 µs（19.6%）、HBM 34%。
- 去掉 pass3 的两次 `vscatter` 只省 98 µs（→254 µs）；说明向量时间分散在
  转换/比较/`vscatter`/`vcadd`，不是单一热点。
- 整行驻 UB 不降 → GM 不是瓶颈；256 打包不降 → chistv2 调用次数不是瓶颈。
- 因此瓶颈是**每元素固定的向量指令条数**（浮点缩放+2 次转换+比较+scatter）。

## 下一步（需决策）

| 方向 | 预期 | 代价/风险 | 范围 |
| --- | --- | --- | --- |
| A. 全量 radix 重写（uint32 键、4×256 bin、trunk running topk） | topk 350→~150 | 高，需重写+调试 | 只改 topk |
| B. score cube/fixpipe 重叠 | score 540→~364（1.49x） | 高，改 score kernel | 需授权改 score |
| C. score+topk 单 kernel 融合 | 接近 max(score,topk) | 最高 | 需重构 |

建议先 B（收益最确定、最大：score 占端到端 59%），但需授权改 score kernel。
A 可作为 topk 独立线的后续。

## 追加：score 流水线（方向 B 第一步）

把 big/small score kernel 的 group 循环 `T.serial` 改为 `T.Pipelined(num_stages=4)`，
让 AIC gemm 与 AIV epilogue 跨 group 重叠。

| case | 基线 score | num_stages=4 | 提升 |
| --- | --- | --- | --- |
| pre-1024-16k | 540.5 | **510.3** | 5.6% |
| pre-512-16k | 285.1 | **273.2** | 4.2% |

- 正确性：与基线 score 输出 **逐元素 maxdiff = 0**（5 个 shape）。
- num_stages 扫描：2→525.8、3→528.8、4→510.3（最优）、6→544.7、8→554.2（L1 压力回退）。
- 已集成进交付文件 `indexer_fwd_v41.py`（big+small 两个 kernel）。
- 归因：自动流水只拿到 ~5%，说明 cube 空转的主因不是 group 间无重叠，而是 epilogue/fixpipe
  本身工作量与 cube 相当；要再降需手工 `T.Stage` 或减 fixpipe 字节（改语义/精度）。

## 追加：topk 消融 + 更多 score 尝试

topk 细化层数消融（pre-1024-16k）：nl=0 305.9、nl=1 320.7、nl=2 335.4、nl=3 350.7 µs
→ 每级细化 ~15 µs，3 级共 ~45 µs（13%），非主项；主项是 3 遍全量扫描 + pass3 两次 scatter。

score 其它尝试：
- epilogue 用 `vaxpy` 融合 vmuls+vadd：510.3 / 285.7（pre-512 反而变差）→ 无收益，未采用。
- T.Pipelined num_stages 扫描已做，4 最优（510.3 / 273.2）。

## C8 端到端（12 case，vs CANN；该轮 CANN 数字抖动大，仅看趋势）

pre-1024-16k 916.4→883.1、pre-512-16k 473.4→469.9（score 5.6% 传导约 3–4%）。
小 shape 因 topk 重编译/卡抖动波动大，未据此下结论。

## 饱和判定

- **Cube：忙时 100% 峰值（363 µs = 378 TFLOPS 地板）——这是唯一真正打满的单元。**
- 墙钟差 = cube 空转 33%（等 fixpipe/epilogue）；自动流水只补 5.6%，再补需手工 T.Stage 或融合。
- topk vector 75.6%、MTE2 19.7%、HBM 34%——均未饱和；但微调无效，只剩 radix 重写（预估 1.27x）。
- 结论：**没有单元在墙钟层面打满；score 的 Cube 是吞吐上限，端到端受限于未融合的 idle 时间。**

## 追加：score 手工 T.Stage（失败）

把 gp 循环改成单 group/迭代 + `T.Pipelined(gpc, num_stages=2, enable_offset=True)`，
`T.Stage(0)`=copy+gemm、`T.Stage(1)`=fixpipe+epilogue+out：
pre-1024-16k **651.7**、pre-512-16k **336.9**（均比自动流水 510.3/273.2 差很多）。
→ 手工 staging 未生效或版本化开销大，未采用。交付保留 C8（自动流水 num_stages=4）。
