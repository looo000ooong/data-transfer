# p37 Lightning Indexer 实验任务

p36 在 P2/P3 跳过 37.5% 的 score 任务，端到端降至 293.5/632.6 µs。同轮 CANN 为 216.8/396.7 µs。以 p36 为控制组，分别验证 top-k 搬运和 score 流水，优先追 P3 的 235.9 µs 差距。 [p36 结果](../../ROUND_p36.md)

## 在 Linux 上启动

从本目录执行下列命令。`probe.py` 默认直接加载仓里的 p36 交付文件，`--candidate` 指向本轮同接口的独立 Python 文件。使用 Linux 已验证的 TileLang、torch_npu、CANN 和 950PR 环境，日志与缓存放在本轮目录之外。

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
export TILELANG_CACHE_DIR=$(mktemp -d /tmp/indexer-p37-cache.XXXXXX)
python probe.py score
python probe.py topk
python probe.py score --candidate /path/to/score_variant.py | tee /tmp/p37-score.jsonl
python probe.py topk --candidate /path/to/topk_variant.py | tee /tmp/p37-topk.jsonl
python probe.py contract --candidate /path/to/contract_variant.py
```

探针记录源码哈希、原始样本和 P50/P90。每个样本先连发多次调用，再同步并摊销到单次。基线和候选交错运行。score 预分配输出，top-k 测 `topk_tl` 完整调用，包含输出分配。这里的组件耗时应和本脚本同轮对照，CANN 端到端沿用 [bench_spec.py](../../bench/bench_spec.py)。

## A 缩短 top-k 的 GM 到 UB 搬运

用 P2/P3 保持 p36 `scan=True`、直方图、compaction 和 `cl<=K` 路径，只把每行 copy 从 `n` 缩到 `ceil(cl/64)*64`。覆盖 `cl=0`、最后一个不完整向量和重复运行后 UB 残留。先看生成代码能否发出对应宽度的 DMA。若动态宽度退化成低效搬运，记录 lowering，再试有限几档静态宽度。把行间 ping-pong 作为独立候选，核对下一行 MTE2 与当前行 Vec 的实际重叠和 UB 用量。

## B 验证 score 的 Cube 与 Fixpipe 重叠

保留 p36 任务映射、512 列 tile、剪枝规则和双缓冲分配。先调整同一 K tile 内 `gp` 的依赖顺序，观察 `g+1` 的 GEMM 能否与 `g` 的 Fixpipe/epilogue 重叠。跨 K tile 是另一组实验。记录 score 可见区误差、墙钟、执行 GEMM 数、AIC/AIV 每核耗时及最大值、Cube/Fixpipe/MTE2/Vec 明细。附生成代码中的 buffer 轮转、K copy 和同步点。p36 的 Fixpipe 132.6/255.3 µs 是每 AIC 平均忙时，收益以墙钟为准。

## C 核对通用接口边界

`contract` 包含两条回归。非单调 lengths 时，组内较早行仍可看见后续 K tile。当前按组末行判断的剪枝需要仅在已知单调时启用，或改用组最大值。`apply_mask=False` 时，探针按全部逻辑列可见判定，即仅排除物理补齐列。另用负权重短用例检查返回槽数、索引和值。p36 可能在这些用例上失败，保留输出用于核对，修改后再运行。

## 回传材料

- P2/P3 同轮 p36、候选的 JSONL，附候选源码或 diff、Linux 版本和启动命令。
- msprof 原始导出与关键生成代码，另记实际 K 搬运字节、每核尾部耗时和 UB 用量。
- 边界检查输出。编译失败时附最小变体和首个完整报错。
- 组件收益稳定后，在同一批输入上跑 p36、候选、CANN 端到端。给出 P2/P3 优先结果，再补 P1–P8。
