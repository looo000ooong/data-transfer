# p38 轮次：11 条候选的组件/端到端结果

来源：`todo/p38/README.md`（用户提供），控制组固定为 Git `487001e` 的 p37 交付。
工作机：162，`ASCEND_RT_VISIBLE_DEVICES=3`（mixed/topk_indices 复测用 4），
torch 2.13.0+cpu / torch_npu 2.13.0.rc1，seed 37。

## 1. 运行方式

```bash
source /home/w00933195/env.sh
export ASCEND_RT_VISIBLE_DEVICES=3
cd dsv41-indexer/todo/p38
python run.py --out /tmp/indexer-p38-01
```

- 每个候选先跑 P2/P3 组件探针，再跑 P1–P8 端到端；两个 signed 候选只跑 contract。
- 每步 600 s 超时，失败后继续下一个候选。
- 每个候选独占 `cache/<候选>`。
- 本轮全部候选均编译通过；唯一的非零退出是 `topk_indices` 端到端在 P3 输入准备时
  遇到设备瞬时错误 507035，换卡/重跑后 topk 与端到端均 pass（见 §6）。

## 2. 组件探针（P2 / P3，候选/基线）

| 候选 | score P2 | score P3 | topk P2 | topk P3 |
|---|---|---|---|---|
| score_fma | **0.955** | 0.999 | — | — |
| score_unroll | 1.470 | 1.446 | — | — |
| topk_cap | — | — | 1.050 | 1.050 |
| topk_max | — | — | 1.002 | 1.001 |
| topk_fill | — | — | 1.002 | 1.005 |
| topk_indices | — | — | **0.971** | **0.968** |
| topk_copy | — | — | **0.914** | **0.911** |
| topk_combined | — | — | 1.014 | 1.013 |
| mixed | **0.953** | 1.000 | **0.902** | **0.901** |

`mixed` 的 top-k 组件单跑：P2 123.85→111.68 µs，P3 244.69→220.52 µs。
`score_fma` 可见区最大误差 3.8e-5（P2）/ 4.6e-5（P3），在 1e-4 容差内；其余候选误差 0。

## 3. 端到端（候选/p37，P1–P8）

| 候选 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
|---|---|---|---|---|---|---|---|---|
| score_fma | 0.989 | 0.980 | 1.000 | 0.991 | 1.001 | 0.986 | 1.007 | 0.993 |
| score_unroll | 1.146 | 1.278 | 1.233 | 0.994 | 0.993 | 0.996 | 1.003 | 1.007 |
| topk_cap | 0.991 | 1.011 | 1.016 | 1.006 | 1.001 | 1.001 | 1.002 | 1.001 |
| topk_max | 0.996 | 1.001 | 0.999 | 0.972 | 1.010 | 1.007 | 1.002 | 1.001 |
| topk_fill | 1.003 | 0.999 | 1.003 | 0.995 | 1.002 | 1.005 | 0.995 | 1.002 |
| topk_indices* | 0.988 | **0.971** | **0.966** | 1.024 | 1.005 | 1.004 | 1.006 | 1.001 |
| topk_copy | 1.003 | **0.972** | **0.966** | 1.004 | 0.976 | 1.018 | 1.001 | 0.991 |
| topk_combined | 1.000 | 1.003 | 1.003 | 0.997 | 0.977 | 0.977 | 0.998 | 1.002 |
| mixed | 0.987 | **0.928** | **0.941** | 1.020 | 1.006 | 1.012 | 0.998 | 0.998 |

`*` topk_indices 用 21:03 的重跑目录（P1–P8 全过）；首次运行在 P3 输入准备时设备报错，
见 §6。mixed 的 P2/P3 在设备 4 复测为 0.924 / 0.933，与上表一致。

原始 p50（µs，节选 P2/P3）：

| 候选 | P2 p37 | P2 cand | P3 p37 | P3 cand |
|---|---|---|---|---|
| score_fma | 383.00 | 375.23 | 664.18 | 664.14 |
| score_unroll | 382.72 | 489.28 | 664.57 | 819.32 |
| topk_cap | 383.36 | 387.44 | 664.10 | 674.69 |
| topk_max | 383.76 | 384.06 | 664.29 | 663.90 |
| topk_fill | 383.09 | 382.69 | 664.46 | 666.51 |
| topk_indices* | 382.96 | 371.82 | 664.08 | 641.35 |
| topk_copy | 383.08 | 372.42 | 664.85 | 642.41 |
| topk_combined | 382.98 | 384.25 | 664.48 | 666.24 |
| mixed | 383.56 | 356.04 | 664.48 | 625.13 |
| mixed（设备4） | 384.97 | 355.56 | 672.18 | 627.50 |

## 4. 契约（signed 候选）

| 检查 | p37 | signed_torch | signed_tilelang |
|---|---|---|---|
| nonmonotone | pass | pass | pass |
| unmasked_logical_width | pass | pass | pass |
| negative_scores | fail（unordered or duplicate index row=0） | **pass** | **pass** |

`mixed` 的契约：nonmonotone pass、unmasked pass、negative fail（与 p37 相同，未改负分数路径）。

## 5. 结论

1. **mixed 是本轮唯一大幅兑现到端到端的组合**：P2 −7.2%（设备 4 复测 −7.6%）、
   P3 −5.9%（复测 −6.6%）；score 组件 −4.7%（P2），top-k 组件 −10%（P2/P3）。
   单项 `score_fma` 只有 P2 −2%，`topk_cap`/`topk_max`/`topk_fill` 单独中性或略差，
   组合后 top-k 组件反而 −10%，说明收益来自 UB 占用/布局的联合变化，不能按单项线性外推。
2. **topk_copy / topk_indices 各自约 −3% 端到端**，且组件 −9% / −3%。
   topk_copy 是本轮最干净的单项（只改搬运宽度与边界 mask）。
3. **score_unroll 明确回退**（组件 +47%，端到端 P2 +28% / P3 +23%），
   `T.unroll(h=32)` 造成代码膨胀/寄存器压力，不采用。
4. **topk_cap 单独 −5% 组件但端到端 +1%**；`topk_combined` 也因此把 copy 的收益吃掉。
   容量收紧只有在与“跳过冗余填充”等组合时才兑现，需按 mixed 的形式使用。
5. **负分数（C2）在 ≤2048 宽度已解决**：signed_tilelang 用有序 FP32 位模式二分找第 K 大阈值，
   三条契约全过；signed_torch 作为独立对照也全过。更宽的行仍走原路径。
6. 本轮无编译失败；`topk_indices` 的 507035 是设备瞬时错误，重跑通过（§6）。

## 6. 设备瞬时错误（507035）

- 首次 `topk_indices` 端到端：P1/P2 通过，P3 的 `fp4_fake_quant` 同步时报
  `device error type 3, error code 507035`；同候选的 topk 组件与 P2 端到端均通过。
- 换设备 4 重跑 P2/P3：全过（P2 0.970、P3 0.966）。
- 回到设备 3 用 `--reuse-source --only topk_indices --all-cases` 重跑：topk + 端到端全过
  （P2 0.971、P3 0.966）。
- 结论：不是候选代码的确定性错误，是设备/上下文瞬时故障；报告保留首次日志与重跑日志。
- 设备生成的 exception dump 名为 `Index_float32_high_performance`（CANN baseline 算子），
  提示故障点在 baseline/设备侧而非候选 kernel；两次失败均在对应候选重跑后通过。
  dump 约 615 MB，已删除，只保留 `raw/device-dump/` 下的 JSON 与异常头 4 KB。

## 7. 产物

- `runs/p38-develop/summary.json`：首轮 11 候选完整 summary。
- `runs/p38-develop/summary_indices_rerun.json`：topk_indices 重跑 summary。
- `runs/p38-develop/raw/`：两轮全部 stage 日志、driver 日志、mixed 复测日志、契约输出。
- `runs/p38-develop/sources/`：`variants.py` 从 `487001e` 生成的候选源码
  （p37 + 11 个候选；`variants.py` 本身已在 `todo/p38/`）。
- 交付文件本轮**未改动**，仍为 p37（`delivery/indexer_fwd_v41.py`）。
  建议下一轮把 `mixed`（必要时叠加 `topk_copy` 的搬运收窄）提升为交付。
