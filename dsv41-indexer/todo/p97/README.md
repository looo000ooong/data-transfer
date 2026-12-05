# p97 最优公开算子交付验收

从 [交付入口](../../delivery/indexer_topk.py) 跑 P1–P8。入口复用既有的 p90/p83/p82/p80 组合，本轮没有新 kernel。p96 的 P7 预绑定实测另列在[交付说明](../../DELIVERY.md)。

本机 WSL 已使用固定提交成功生成全部七份 ASC。P1、P2、P3、P4、P5、长 decode score 和 top-k 的 SHA-256 前缀依次为 `d4c5a7b3`、`9fc381ae`、`90529253`、`d6fbe0c0`、`6b7eed7e`、`4e32eea7`、`d9528d48`。以工作机同构建 ASC 为准。

## 工作机

在 `data-transfer` 根目录启用 Ascend950PR 实卡环境，使用 TileLang `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` 和与 p96 相同的 CANN 9.2 `li920` LightningIndexerV2。整轮用同一张空闲卡。

```bash
bash dsv41-indexer/todo/p97/run.sh /tmp/p97-delivery
```

1. 导出交付路径的七份工作机 ASC。P6、P7、P8 在 harness 中均是 32768 个压缩 key，共用 score 和 top-k 的两份 ASC。记录环境、源码和 ASC 哈希，并核对 P3 FP32 阈值桶精排、P4/P5 的 scratch 交接以及 P6–P8 的两个提交。
2. 每例用同一套 Q/K/weights 对照独立 FP32 参考，检查有效索引升序、分数、掩码和 padding。交付与 CANN 均走完整公开调用，输入准备和 CANN metadata 在计时外。每例两轮交错计时并反转起始顺序，保留每轮 p50、p90 和 16 个原始均摊样本。P3 另跑同卡独立进程的 CANN 参考，用于识别混测时的基线偏移。
3. 回传输出目录的日志、ASC 和哈希，结果表逐例列两轮交付/CANN 的 p50/p90 和 `CANN ÷ 交付`。八例精度须全部通过。只有两轮 p50 和 p90 都低于 CANN 才标为稳定领先，交叉的样本照实标为波动。P3 同时报告独立进程分母。若遇 `507035`，保留失败日志，换健康卡使用新输出目录整轮重跑。无需采 profiler 数据。
