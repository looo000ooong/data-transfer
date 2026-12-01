# p38 工作机执行说明

从仓根执行。批跑器从 Git 提交 `487001e` 生成 p37 控制组和 11 份可独立修改的完整算子源码。Linux 端负责 JIT、正确性、计时和必要的后端适配。

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
cd dsv41-indexer/todo/p38
python run.py --out /tmp/indexer-p38-01
```

每个性能候选先跑 P2/P3 组件诊断，通过后默认在 P1–P8 上逐例检查正确性并测量端到端耗时。P1 覆盖短 prefill，P2/P3 覆盖长 prefill，P4–P8 覆盖 decode。仅定位长 prefill 时可加 `--quick`。两个 signed 候选只跑契约检查。各候选独占缓存和测试进程。每步默认限时 600 秒，失败后继续跑下一个候选。任一步失败时，总命令最终返回非零。目录包含 `sources/`、`cache/` 和带时间戳的日志目录。日志里的 `p36` 是复用 p37 组件探针时的旧标签，实际控制源码来自固定的 p37 Git 对象，日志有路径和哈希。

## 本轮实现

| 候选 | 与 p37 的差异 | 优先核对 |
|---|---|---|
| score_fma | 两处大 tile 加权累加换为已有示例中的 vaxpy | 指令数、舍入误差、端到端 |
| score_unroll | 展开 32 个 head 的归约循环 | Vec 时间、代码体积、寄存器溢出 |
| topk_cap | 对扫描模式的 2048 列将候选容量从 8192 降到 2048 | 每行清零量和 UB 占用，最多只可能保留 2048 列 |
| topk_max | 先逐 lane 累积最大值，每行末尾仅做一次横向归约 | max pass 指令数 |
| topk_fill | 完整扫描路径已经满足 cl>K 时省去尾部填充 | cl 在 K 两侧、输出 barrier |
| topk_indices | 候选索引和输出索引直接用 int32 scatter | 后端支持、顺序、索引转换指令 |
| topk_copy | p37 短 DMA 配合仅在部分向量上做边界 mask | 与之前的组件收益对照 |
| topk_combined | 合并短搬运、容量收紧和向量最大值 | 组合是否兑现到端到端 |
| mixed | score FMA + top-k 容量收紧、向量最大值、跳过冗余填充 | 两个 kernel 一起改时的端到端结果 |
| signed_torch | 用 NPU torch topk 和 gather 作为有限有符号分数的独立对照 | 负值、无效槽、升序 |
| signed_tilelang | 对宽度 ≤2048 用有序 FP32 位模式查找第 K 大阈值，再按索引输出并限制等值配额 | 负值契约和后端编译，标量扫描用于验证算法 |

p37 组件提速和端到端提速存在差异。跨 kernel 重叠仍需设备时间线验证。本轮端到端将实际候选和 p37 交替计时，生成一次输入并复用，量化、编译、metadata 准备和正确性检查均在计时外。CANN 与两份候选使用相同的 fake-quant 输入，其他参数沿用 bench_spec。记录设备环境、原始样本及 P50/P90。旧表的 CANN 输入预处理存在差异，优先看本轮对照。

## 工作机修复与回传

先看日志目录中的 `summary.json`，定位失败的 stage。在本地生成的 `sources/<候选>.py` 上修复后，用同一目录重跑；旧日志会保留。可用以下命令复测单个候选及全套 case。

```bash
python run.py --out /tmp/indexer-p38-01 --reuse-source --only topk_indices
python run.py --out /tmp/indexer-p38-01 --reuse-source --only topk_combined --all-cases
```

对 mixed 另跑 top-k 组件探针可隔离误差。若性能与墙钟分解不符，采集同次调用的 msprof 时间线和 Cube/Fixpipe/Vec/MTE2。signed_tilelang 的测试目标限于有限 FP32、驻 UB 的短行；更宽的行沿用原路径。准备提升为交付前再跑完整正确性矩阵和 P1–P8。回传 summary、组件和端到端日志、实际改过的候选源码及首个编译错误，缓存可以留在工作机。
