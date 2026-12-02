# p56 P4 score 核的列分片

本轮在 p55 回传前先登记 P4 仿真提出的分片实验。p55 的 P5/P7 结果到齐后补入同轮分析，并据此选定整次调用的 top-k 对照。下面的 score 单段对照冻结 p50，避免同时修改选择器。

## 核心对照

P4 是 `B=1、S=1、C=2048、K=512`。现有 score 启动 28 个 Cube block，按 256 列切成 8 个实际任务。一条静态 MMAD 在 8 个活跃 block 上各执行一次。独立 top-k 按行切分，所以只有一个有效 Vector block。

| 版本 | 每个 score tile 的列数 | 活跃 Cube block | 每个配对 AIV 的列数 |
|---|---:|---:|---:|
| `p50_hist_register` | 256 | 8 | 128 |
| `p56_p4_n128` | 128 | 16 | 64 |

两个版本都沿用 28 block 网格、原算术及原 top-k。候选只在 `bsz=1、rows=1、n=2048` 的 score 分派中改 tile。WSL `wyl` 用 TileLang `b1950fcb` 已证明 p50 的同一 score 模板以 N=128 能生成 `asc_mmad`，每个 block 的分派条件使用 `n >> 7`。ASC 在容器 `/tmp/indexer-p4-inspect/P4-score-128.asc`。工作机精度和时延待验。

```bash
cd dsv41-indexer/todo/p56
OUT=$(mktemp -d /tmp/indexer-p56.XXXXXX)
python build.py "$OUT/sources"
for name in p50_hist_register p56_p4_n128; do
    python check_score.py "$OUT/sources/$name.py" >"$OUT/P4-$name-dense.log" 2>&1
done
for i in 4 5 7 1 2 3 6 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p50_hist_register p56_p4_n128 \
        >"$OUT/P$i.log" 2>&1
done
```

1. P4 同设备、同轮交错对照。先校验 2048 列 dense score 与 CPU 参考，并检查前后 tile 和两路 AIV 半片的交界。再检查整次调用的 top-k 值、升序索引和填尾。P1–P8 均记录独立精度和端到端 p50/p90。
2. 仿真需覆盖完整网格，核对动态参数 `n=2048`、block dim 28 和每个活跃核的 MMAD 次数。分开统计 Cube、Fixpipe、GM 到 L1、AIV epilogue、写回和最晚完成的 block。动态 trace 应看到 8 对 16 个 Cube block 各一次 MMAD。保存收集范围和原始 trace。
3. 上板分别记录 score 设备时间、独立 top-k 设备时间、完整调用 p50/p90、busy/span 与两段之间的间隔。P4 的历史 score 核约 2.7 µs，重点验证缩短单核关键路径能否抵消更多 Q/weights 读取及固定开销。实际减少 score 且整次调用无退化，才进一步试更细分片。
4. 28 核方向留作第二阶段。64 列切法会产生 32 个 tile，28 个核中至少有块要多处理一个 tile。每 AIV 只有 32 列，当前 64 列向量循环不能直接使用，需另做 32 lane 尾掩码或改 AIV 列所有权，先在 WSL 核对搬运、给定向量掩码以及 GM 回写每段无重叠，再验正确性。记录最大单核负载与设备时长。

回传 `ROUND_p56.md`、`RESULT.md`、P1–P8 原始样本、P4 dense score 误差、设备/TileLang/CANN 身份和仿真/板卡 trace 路径。
