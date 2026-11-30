# ANALYSIS_DATA（p9-develop）

- contract: operator-harness/analysis-data@1
- project_id: dsv41-indexer
- run_id: p9-develop
- candidate: repos/operator/examples/indexer/indexer_fwd_v41.py（C5）
- environment: ubuntu162-ascend950pr r1；msprof 卡 0，计时卡 3
- status: ready

## 采集命令

```
msprof op --aic-metrics=ArithmeticUtilization,PipeUtilization,Memory \
  --kernel-name main --launch-count=1 --replay-mode=kernel \
  --output=runs/p9-develop/prof17 \
  /home/w00933195/tileops-venv/bin/python runs/p9-develop/worker_c17.py 1024 16384
```

## 逐版本 pipe 占用（pre-1024-16k，AIC / AIV 均值）

| 版本 | Task µs | cube | mte1 | mte2 | fixpipe | aiv vec | vf/simt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C4 | 829 | 46.4% | 55.3% | 34.4% | 27.6% | 45.2% | 45.2/0 |
| C13 | 785 | 50.6% | 7.7% | 32.7% | 31.5% | 86.2% | 86.2/0 |
| C14 | 612 | 66.4% | 43.1% | 36.1% | 41.9% | 62.2% | 62.2/0 |
| C17 | 533 | 71.7% | 46.5% | 31.0% | 71.3% | 67.2% | — |

## 覆盖

| 项 | 覆盖 |
| --- | --- |
| case | pre-1024-16k（msprof）；12 case（计时） |
| kernel 阶段 | score kernel 单次 launch |
| 指标 | ArithmeticUtilization / PipeUtilization / Memory |
| 未覆盖 | mask kernel 单独 msprof；MSTX；多 case msprof |

## 观察与限制

- 观察：cube 忙时 382 µs ≈ roofline 地板 364 µs，cube 侧已基本到顶。
- 观察：fixpipe 71.3%（380 µs）成为与 cube 并列的瓶颈，来自 L0C→UB 的 dual_copy（64MB / 380 µs ≈ 168 GB/s）。
- 观察：blk_n=256（UB 行距 512B）会让 epilogue 慢 1.8x，是 C13 失败的直接原因。
- 限制：msprof replay 533 µs 与 wall 543 µs 同量级，用于归因，不作验收。
