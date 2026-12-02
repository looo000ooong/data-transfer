# p46 按设备任务拆分候选

控制组固定 p43 hybrid，独立正确性覆盖 P1–P8。p45 的记录是设备任务，不等于 Python 或 runtime launch 次数。P2 是 BroadcastTo 3.40 µs 加一对约 230.58 µs 的 C/V 任务，CANN 也有同名双 stream 任务。P4 三条几乎等长的任务要用 correlation 和时间戳归属。采集中的首尾 span 用于找空档，约 50/63 µs 不能直接外推成常规计时能回收的 launch 开销。

1. **P1 继续恒等输出融合。** score C/V 约 15.9 µs，独立 top-k 约 7.49 µs。优先用 p41 M-split 的整行所有权，把有效 score、顺序索引和无效填尾写进同一 kernel。15.9 µs 是现有 score 段参考，融合后还需计索引写回。用离线 IR 检查行映射和实际 launch，再上板。
2. **P2/P3 保留 UB 融合。** 设备 busy 差 CANN 20.45/90.30 µs，P3 是吞吐主线。给 P3 采同一个混合核、同一次调用的 Vec/Fixpipe 等待和事件，再选归约或选取优化。C/V 两路区间几乎重合只能说明核同时活跃，不能推出 top-k 已经完全隐藏。
3. **长度元数据作为小型单变量探针。** `build.py` 生成原版 hybrid 与 compact_lengths。每个 query 的广播长度从 64 个 int32 改为 8 个，按 32 字节对齐搬入。P2/P3 同输入查 M-split 方向和 lengths 边界，再计时。它仍调用 BroadcastTo，预期收益是少搬元数据。只有完整调用证据支持才继续试消除该辅助任务。
4. **P4–P8 按两种口径验。** 先对齐短/长 decode 的设备任务和低开销正式计时，再评估省辅助提交或独立 top-k 的收益。P4/P5 busy 已小于 CANN，避免以牺牲 K 分片并行换单 launch。P6 的 top-k 是最大单段，单独采集。

```bash
cd dsv41-indexer/todo/p46
OUT=$(mktemp -d /tmp/indexer-p46.XXXXXX)
python build.py "$OUT/sources"
for c in P2 P3; do
    python ../p40/validate.py "$OUT/sources" "$c" hybrid compact_lengths
done
```

原始 trace 太大时按 case 切分。至少回传每条设备任务的时间戳、stream、correlation/launch、名字和角色，以及选择的实际构建与同轮八例结果。

WSL TileLang `b1950fcb` 已对 8 行、1 block 的 compact_lengths 生成设备源码。两个 AIV 各发一条 32 字节 GM→UB DMA，GM 起点相差 8 个 int32。生成代码在容器 `/tmp/p46-compact.asc`。Linux 仍需验证全量 P2/P3 的精度及计时。
