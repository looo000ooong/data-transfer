# p72 定位 MTE2 空泡、忙时与有效带宽

当前对照为 p71 的 `p70_p2_n256_stage3`。本轮优先 P3，再用 P1/P2 确认同类现象的范围，用 P5 score 作为重叠正对照。P3 仿真已看到重叠随区段变化，保留已有描述。工作机只采普通 PMU CSV，不采 PipeTimeline、指令时间线或流水交集。

## 已提取的历史实卡数据

使用 p65 归档的 `Memory.csv`、`PipeUtilization.csv`、`L2Cache.csv` 和 `OpBasicInfo.csv`。下表仅为 P3 AIC 的 GM→L1。每个活跃带宽先按核计算再取中位数，任务带宽为全核字节和除以 task 时长。

| 构建 | 设备 | 任务时长 | GM→L1 总量 | MTE2 忙时中位数 | 忙时占比中位数 | 活跃带宽中位数 | 任务带宽 |
|---|---:|---:|---:|---:|---:|---:|---:|
| p60 | 4 | 442.02 µs | 704.13 MiB | 201.62 µs | 47.3% | 130.46 GB/s | 1670 GB/s |
| p64 | 4 | 439.58 µs | 704.13 MiB | 202.14 µs | 47.5% | 130.25 GB/s | 1680 GB/s |
| CANN | 5 | 417.12 µs | 608.68 MiB | 203.87 µs | 63.4% | 108.07 GB/s | 1530 GB/s |

p64 的 AIC L2 读命中率中位数约 90.9%，AIV 的 GM→UB 约 3.26 MiB，MTE2 忙时中位数为 55.86 µs。历史 CANN 和 TileLang 使用了不同设备及任务映射，表中差值只用于确定对照方向。历史 p64 的 GM→L1 PMU 是 704.13 MiB，静态 Q/K payload 是 704 MiB，支持归档 `KB` 按 1024 字节解释。当前 P3 N256 在标准 causal lengths 下的静态 payload 是 **640 MiB**，其中 Q 64 MiB、K 576 MiB。当前 P2 N256 对应 **320 MiB**。这是校验流量量级的计算，当前板测 MTE2 忙时和有效带宽仍待回传。

## 快速采集

```bash
cd dsv41-indexer/todo/p72
OUT=$(mktemp -d /tmp/indexer-p72.XXXXXX)
bash collect.sh "$OUT"                    # P3、P1、P2、P5 score、copy-hot
# 仅在需要区分 L2 与大工作集或确认 CANN 差异时追加
bash collect.sh "$OUT" copy-stream cann-P3
```

所有采集在同一张 950PR、相同频率与 profiler 版本进行。脚本每次只命中一个目标 kernel，记录 `OpBasicInfo` 和源码哈希。P1 用原始 256 个 key。P5 取第一个 `main_kernel`，核对确实为 score 且 AIC 有 GM→L1 数据。普通 P1–P8 计时直接沿用 p71 的同轮基准，只有设备或应用环境变更才另跑一轮普通回归。

默认采 `Memory,PipeUtilization,L2Cache`。若组合不支持，先尝试 `MTE2_METRICS=Memory,PipeUtilization`。如必须分开采，可独立回传 CSV 与 pass 对应关系，优先用 `PipeUtilization.csv` 的原生活跃带宽和 `Memory.csv` 的流量分析，保留各自的 task duration。没有匹配的采集范围时，不把不同 launch 的字节和忙时合成活跃带宽。

`copy-hot` 用 28 个 AIC 共享约 4 MiB 的 key 源，按 P3 相同的 64 KiB BF16 GM→L1 ND→NZ 粒度传输。每核 64 次搬运，用小 GEMM 消费输入并在末尾校验。它给出同设备、同通路、低消费开销下的实测参考。可选 `copy-stream` 让各核读取独立地址，工作集约 112 MiB，再用 L2 命中率验证两种模式是否真的覆盖不同访存行为。校验搬运数据量或带宽异常时保留 ASC 与日志。参考核仍含计算和同步，观测到的是可达速率。

两版在 WSL 已生成 ASC。热读与流读均有两个 K L1 槽、64 步搬运、每步一个 M16 GEMM、循环尾一次 Fixpipe。热读在各核共用的 K 地址范围取数，流读使用 block id 隔开 K 地址。两版的实卡输出校验与计数待测。

## 判读与回传

- **搬运时间**看 P3 每核 MTE2 忙时、占比和慢核。pipe 忙时与总核时长之差包含多种空闲区段，具体空泡的位置沿用用户已有仿真描述。
- **有效带宽**看 GM→L1 字节数除以对应核 MTE2 忙时，与 `copy-hot` 及 P5 的活跃速率对比。优先检查 L2 命中、活跃核数和频率是否接近。P5 活跃核数与 P3 不同，主要作重叠对照。工具的通路利用率百分比和原生 GB/s 字段单独保留。任务 GM→L1 带宽采用共同的 task duration，与 HBM 带宽及活跃速率分开。
- **定位下一步**。P3 活跃带宽接近同条件参考值而忙时仍长，先找重复搬运或提高计算覆盖。活跃带宽显著低于参考时，结合同轮 L2、每核 DMA 指令数与每指令平均字节，区分访存供给、搬运粒度和发射等待。若参考核本身有空泡或较低命中率，仅能给出已测可达速率，不能判定硬件跑满。
- 回传各次原始 `OpBasicInfo.csv`、`Memory.csv`、`PipeUtilization.csv`、可用的 `L2Cache.csv` 和脚本生成的 `mte2.json`。保留设备、CANN/TileLang 版本、失败日志。归纳 P3 与参考的流量、忙时、活跃带宽、任务带宽和 L2。用户这轮无需补仿真。

复算历史表可运行 `python summarize.py ../../runs/p65-develop/raw/diag/p64`，其他目录以同一方式传入。只有确认 profiler 单位按十进制 KB 解释时，才传 `--kb-bytes 1000`。
