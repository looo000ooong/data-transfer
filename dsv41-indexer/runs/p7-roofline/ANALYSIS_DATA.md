# ANALYSIS_DATA（p7-roofline）

- contract: operator-harness/analysis-data@1
- project_id: dsv41-indexer
- run_id: p7-roofline
- candidate: repos/operator/examples/indexer/indexer_fwd_v41.py（C2，未 commit）
- environment: ubuntu162-ascend950pr r1；msprof 用卡 0，计时用卡 3
- status: ready

## 候选与调用链

`indexer_fwd_v41(q,k,w,compress_lens)` → `_score_kernel`（main_kernel，mix，
32 blocks / 64 mix blocks）+ `_mask_kernel`（main_kernel）。msprof 只采集
score kernel 的一次 launch（`--kernel-name main --launch-count=1
--replay-mode=kernel`，`main_kernel` 即 `main` prim_func）。

## 采集命令

```
source /home/w00933195/env.sh; export PATH=/root/miniconda3/bin:$PATH
msprof op --aic-metrics=ArithmeticUtilization,PipeUtilization,Memory,Occupancy,Roofline \
  --kernel-name main --launch-count=1 --replay-mode=kernel \
  --output=runs/p7-roofline/prof \
  /home/w00933195/tileops-venv/bin/python runs/p7-roofline/worker.py 1024 16384
```

roofline：

```
calculate_mfu.py --device 950pr --device-cores 28 --cores 28 --dtype bf16 \
  --useful-ops <2*m*n*32*128> --time <T> --unit us
calculate_roofline.py --input runs/p7-roofline/<case>.json
```

## 覆盖

| 项 | 覆盖 |
| --- | --- |
| case | pre-1024-16k（msprof）；5 个代表 case（roofline） |
| kernel 阶段 | score kernel 完整一次 launch |
| 指标 | ArithmeticUtilization / PipeUtilization / Memory / MemoryUB / MemoryL0 / L2Cache / ResourceConflictRatio / OpBasicInfo |
| 未覆盖 | mask kernel 单独 msprof（用拆分计时替代）；多 case msprof；MSTX 选区 |
| 设备覆盖 | 32 blocks 全量，含全部 28 AIC / 56 AIV |

## 原始观测

- OpBasicInfo：`main_kernel, mix, Task Duration 5208.44 us, Block Dim 32, Mix Block Dim 64, Freq 1650`
- AIC 均值（32 blocks）：cube 0.1206、mte1 0.1437、mte2 0.4408、fixpipe 0.0719、scalar 0.0267
- AIV 均值（32 blocks）：vec 0.8885、simt_vf 0.8885、vf 0.0000、scalar 0.0396、mte2 0.0868、mte3 0.0765
- AIC L2 读命中 99.755%；AIV L2 读命中 98.54%
- UB：读 36.0 GB/s、写 12.4 GB/s；AIC 主存读 25.5 GB/s
- ResourceConflict：aiv_vec_wait_ratio 0.9987（vector pipe 长期等待依赖）

## 观察与限制

- 观察：AIV vector pipe 88.9% 忙，但 vf_ratio=0，全部是 SIMT VF；Cube 仅 12.1%。
- 观察：32 blocks / 28 AIC 为 2 波，单 block 2643 µs，总时长 ≈ 2×2643。
- 限制：msprof replay 的 5208 µs 与 wall 5140 µs 一致，可用于归因，不作为正式性能验收。
- 限制：roofline 的 HBM 1.6 TB/s 为产品规格，非实测；cube 峰值为白皮书 378 TFLOPS。
