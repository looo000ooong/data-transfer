# p93 · P7 分配开销与分片就绪

p92 的 4K 选择器单测省 0.7–1.3 µs，完整 P7 仍约 21.1 µs，当前入口约 18.7 µs。先拆出公开入口、工作区分配和设备任务，再决定是否重排 score 的归属。

## 可直接上板的 P7 对照

| 路径 | 对照用途 |
|---|---|
| `current_public` / `current_bound` | 同一套当前两提交 kernel，量公开调用与预分配计时的差距 |
| `p92_public` / `p92_reuse_work` | 同一 p92 整核，后者绑定输入视图并复用 score 和候选工作区，仍每次返回新输出 |
| `p92_bound` | 同一整核，进一步预分配输出，仅量诊断延迟 |
| `cann` | BF16 输入、返回值的同轮对照 |

```bash
bash dsv41-indexer/todo/p93/run.sh /tmp/p93-p7 --pmu
```

固定同一张健康的 950PR、TileLang `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` 与 CANN 9.2。跑两轮反序，回传 p50/p90、原样本、环境、ASC 和精度。验证 32768/30001 动态长度，以及 `p92_reuse_work` 的输出持有。`--pmu` 只采两组汇总，确认当前的 score/top-k 两条记录及 p92 的单核记录是否命中，保存 `OpBasicInfo`、`Memory`、`PipeUtilization`。工作机无需采 PipeTimeline 或统计流水交集。

WSL 的脚本检查和 p92 ASC 交接检查已通过，ASC 哈希与实卡回传 `cffed726…7440a` 一致。

## 分片就绪可行性

在固定 WSL 构建中，`GetCrossCoreSyncScope` 只将 0/1/2/4 映射到 `inter`、`subblock`、`block`、`intra`。`EmitCrossCoreSync_` 的参数只有模式、pipe 与 flag ID，没有任意多 block 的参与核掩码。p92 的每个逻辑分片由多个 mixed block 供数，单改 flag ID 无法把当前全局等待变成 8 个分片内等待。

若预分配后 p92 仍慢，下一候选先在 WSL 改 score 的归属，让局部选择复用同一 mixed block 内的同步，核对全局归并前只剩一道全局等待。与此同时记录实际启用的 AIC 数、局部候选数和 score 工作区变化，再决定是否上板。当前 p93 工作机任务仅测开销拆分；分片就绪方案待 ASC 可验证后单独上板。
