# ANALYSIS_DATA（p8-develop）

- contract: operator-harness/analysis-data@1
- project_id: dsv41-indexer
- run_id: p8-develop
- candidate: repos/operator/examples/indexer/indexer_fwd_v41.py（C4 = C10+C11 分派）
- environment: ubuntu162-ascend950pr r1；msprof 卡 0，计时卡 3
- status: ready

## 采集命令

```
msprof op --aic-metrics=ArithmeticUtilization,PipeUtilization,Memory,Occupancy,Roofline \
  --kernel-name main --launch-count=1 --replay-mode=kernel \
  --output=runs/p8-develop/prof10 \
  /home/w00933195/tileops-venv/bin/python runs/p8-develop/worker_c10.py 1024 16384
```

## 逐版本 pipe 占用（pre-1024-16k，AIC / AIV 均值）

| 版本 | Task µs | cube | mte1 | mte2 | fixpipe | aiv vec | aiv mte2 | aiv mte3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C2 | 5208 | 12.1% | 14.4% | 44.1% | 7.2% | 88.9%(SIMT) | 8.7% | 7.7% |
| C4 | 3538 | 17.1% | 20.4% | 74.9% | 10.2% | 16.6% | 15.9% | 11.1% |
| C5 | 2278 | 26.1% | 31.1% | 36.1% | 15.5% | 25.4% | 23.2% | 16.6% |
| C7 | 1630 | 35.8% | 42.6% | 49.5% | 21.3% | 34.9% | 31.0% | 11.9% |
| C10 | 829 | 46.4% | 55.3% | 34.4% | 27.6% | 45.2% | 16.6% | 15.4% |
| C11 | 964 | 39.5% | 10.0% | 50.9% | 29.6% | 71.1% | 25.1% | 33.9% |

## 覆盖

| 项 | 覆盖 |
| --- | --- |
| case | pre-1024-16k（msprof）；12 case（计时） |
| kernel 阶段 | score kernel 单次 launch |
| 指标 | ArithmeticUtilization / PipeUtilization / Memory / MemoryUB / MemoryL0 / L2Cache / ResourceConflictRatio / OpBasicInfo |
| 未覆盖 | mask kernel 单独 msprof；MSTX 选区；多 case msprof |

## 观察与限制

- 观察：C10 的 GM→L1 为 14.0 MB/核（C5 为 8.3 MB/核），因 mchunks=32 增加了 K 重载，
  但换来 grid 均衡，净收益 2.7x。
- 观察：C11 的 mte1 降到 10%（K 常驻 L0B），但 AIV vec 升到 71%，大 m 反而更慢。
- 限制：msprof replay 时长（829 µs）与 wall（788 µs）同量级，用于归因，不作验收。
- 限制：HBM 1.6 TB/s、cube 378 TFLOPS 为产品规格，非实测。
