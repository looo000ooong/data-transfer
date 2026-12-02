# p53 验证长 decode 的分片 top-k

p52 尾清零通过八例和边界精度，但 P2/P3 的相对变化只有 −0.01%/+0.17%，P6/P8 的独立 top-k 仍约 10.85/10.78 µs。继续用 `p50_hist_register` 作为交付和同轮对照。p53 切换到工作划分，先确定长 decode 的选择器是否值得按 K 列分片。

## 独立组件对照

对完整可见的 32768 列 decode 把同一个 score 行分成 2、4、8 个连续 shard，用现有 top-k 核一次并行做各 shard 的 K=512，再对拼接结果的 1024、2048、4096 列做同一个选择器。现有实现的输出索引按列位置升序，归并返回的是局部候选列表中的位置。将局部索引加 shard 基址再 gather 可恢复全局列索引。并列时本仓精度契约允许选择分数相同的索引子集，仍检查值、索引范围和升序。

任意分片内被排除的分数都有至少 K 个同片分数不小于它，所以完整选择的前 K 个分数可以由局部候选恢复。本轮原型只接受 benchmark 中完整可见的 P6/P7/P8，score 预先算一次。重映射用 torch 的 add/cast/gather，正式端到端优化需要把这一步放入归并核，并处理部分可见行、空片与填尾。本轮测分片可并行化的收益上限，以及归并和驱动成本。

```bash
cd dsv41-indexer/todo/p53
OUT=$(mktemp -d /tmp/indexer-p53.XXXXXX)
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py ../../runs/p52-develop/sources "P$i" p50_hist_register \
        >"$OUT/P$i-control.log" 2>&1
done
for case in P6 P7 P8; do
    for shards in 2 4 8; do
        python sharded_topk.py --case "$case" --shards "$shards" \
            >"$OUT/$case-$shards.log" 2>&1
    done
done
for shards in 2 4 8; do
    python sharded_topk.py --case P6 --shards "$shards" --fixture ties \
        >"$OUT/P6-$shards-ties.log" 2>&1
done
```

- 原型通过 independent top-k reference 后再采 P6/P8 的 `--profile flat` 和最优 shard 数的 `--profile sharded --shards N`。两种模式都在输入和 JIT 预热同步后采单次调用，trace 路径为当前目录的 `trace-CASE-VARIANT-N`。从真实事件确认采到一次平面 selector，或局部、归并和索引恢复。保留完整调用 span、设备忙时和每段区间。脚本输出的分段墙钟可定位主机开销，不能直接相加当设备收益。
- 只有局部选择与精确归并产生可复现的设备时间余量，才值得继续实现单独的 TileLang 归并及索引恢复。否则保留现有长 decode 路径。P4/P5 同轮复测完整调用，确认争用影响。P1 保留专用核，P2/P3 保留 UB 融合与 p50 直方图寄存器路径，全部重跑正确性和 p50/p90。

## P3 继续补采

p50 的逐指令 trace 有截断，p51/p52 尚无足以解释跨组 C/V 的阶段时间。沿用 [p51 的诊断说明](../p51/README.md)，在相同的 p50 控制组上分别采 `Source,PCSampling` 和干净版 `Default,PipeTimeline`。输出实际 core/pipe 与覆盖，按 ASC 标识 selector 期间 Cube 的运行和等待、Fixpipe 到 AIV 的交接及返槽等待。p53 不改变 P3 kernel 的 C/V 调度。

回传 `ROUND_p53.md`、`RESULT.md`、P1–P8 对照日志、分片的样本与正确性、原始 trace 或路径、设备号与 TileLang/CANN 身份。P6/P7/P8 同形状下若 CANN 分母漂移，保留同设备的重复样本与实际 kernel 名。

## WSL 离线证据

`wyl` 经 `/workspace/use_tilelang_main.sh` 使用 TileLang `b1950fcb`，生成了 2/4/8 个 shard 的局部选择及对应归并的六份 ASC，位于容器 `/tmp/indexer-p53`。用 PyTorch CPU 精确选择验证了三种分片的索引恢复，随机和并列输入恢复的全局分数均匹配单次精确 top-k。950PR 上 TileLang 选择器的执行精度和收益待测。
