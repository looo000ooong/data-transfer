# p44 轮次：分形状验证融合收益

来源：`todo/p44/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=3`。本轮按 README 顺序逐项验证，原则是不在单项上卡太久。

## 1. 结论先行

1. **P1 恒等输出：本轮未落地。**
   - torch 版（跳过 `topk_tl`，`arange + where`）精度 pass，但 **46.53 µs**，
     比 hybrid 的 25.98 µs 慢 79%。
   - TileLang 恒等 kernel 连续撞三个限制：`T.Parallel` 的向量 store 触发
     `ScalarDcacheBypass`；`SIMD_VF` 内禁止读 GM `cl`；把 `cl` 搬到 UB 后，
     `vsts` 到 UB 的向量 store 仍触发同一 pass。要真正写进 score epilogue，
     还需要在 `dual_copy` 的列分片里拿到 `sid`，本轮未继续。
2. **P4/P5 短 decode 融合：不可行。** 放宽分派让 `n=2048, topk=512` 全走
   `_paired`：P4（B=1,S=1）launch 失败 `argsSize is invalid (0)`；
   P5（B=16,S=1）能 launch 但结果全错（512/512 mismatch，max abs 96.3）。
   原因：`_fused_kernel` 的行布局假设 `rows_per_tile=qg*gpt` 且
   `rows_per_batch>1`，decode 的 `S=1` 不满足。
3. **P2/P3 保留 M-split UB**，本轮无新改动；P43 的 237.62 / 459.81 µs 仍有效。
4. **P6–P8 保留长 decode 分片**，本轮无改动。
5. **设备时间未采完。** `msprof op` 可运行（无 MSTX 时），但：
   - MSTX 未绑定（`external profiler did not bind the MSTX range`）；
   - `--launch-count=1` 命中的是输入预处理的 `Cast` kernel（27.76 µs，56 blocks）；
   - `--kernel-name=main_kernel` 未命中，且一次运行出现设备错误 507035；
   - `--launch-count=10` 在 280 s 超时。

## 2. P1 恒等输出的三次尝试

| 版本 | 做法 | 结果 |
|---|---|---|
| `hybrid_p1ident.py` | `arange + where`，跳过 `topk_tl` | 精度 pass，46.53 µs（更慢） |
| `hybrid_p1ident2.py` v1 | `T.Parallel(kk)` 直接写 idx | `ScalarDcacheBypass: vector-valued buffer store not implemented` |
| `hybrid_p1ident2.py` v2 | `SIMD_VF` 内 `vdup(cl[row])` | `BufferLoad from global 'cl' inside SIMD_VF not allowed` |
| `hybrid_p1ident2.py` v3 | `cl` 先搬 UB，`vsts` 到 `idx_ub` | 仍触发 `ScalarDcacheBypass` 向量 store |

- P1 走 `_score_kernel_big`；它的 epilogue 用
  `T.dual_copy(ob_half, o[base:base+blk_n])` 把 512 列按列分给两个 AIV。
  写索引时每个 AIV 需要自己的列基址（`sid*half`），但 big kernel 是 `T.Kernel`，
  没有 `sid`。这是下一步要解决的入口。
- 同轮 CANN 在 P1 波动较大（本次 36.86 µs，之前 21.23 µs），46.5 vs 26 的差距
  仍远超噪声。

## 3. P4/P5 融合失败

`hybrid_allfused.py` 把 batched/single 的分派条件放宽为
`n=2048, topk=512`，其余不变：

- P2/P3：pass，236.78 / 460.32 µs（与 hybrid 一致）。
- P4：`aclrtLaunchKernelWithHostArgs ... argsSize is invalid (0)`。
- P5：结果全错。

结论：融合 kernel 只适用于 prefill 的 P2/P3；decode 需要独立特化，
不能靠放宽分派统一。

## 4. 设备时间采集现状

可用的最小命令（MSTX 不可用，去掉脚本和工具两侧的 MSTX 参数）：

```bash
msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory \
  --launch-count=1 --replay-mode=kernel --output="$OUT/P2-diag" \
  /home/w00933195/tileops-venv/bin/python profile_case.py "$OUT/sources/hybrid.py" --case P2
```

- 成功产出 `OpBasicInfo.csv`、`PipeUtilization.csv`、`MemoryUB.csv` 等，
  但 `--launch-count=1` 命中的是 `Cast_*`（27.76 µs，56 blocks），不是我们的 kernel。
- 需要按真实 kernel 名或 launch skip 选择；本版本 `--kernel-name=main_kernel`
  未命中，`--launch-count=10` 超时。
- 下一步：先用一次完整调用 trace 确认融合 kernel 的实际名字与 launch 序号，
  再用 `--kernel-name`/skip 精确选择；或改用 `torch_npu_measure.py` 的
  设备区间并集协议。

## 5. P1–P8 状态

本轮没有新的完整 P1–P8 数据；统一候选仍是 p43 `hybrid`：

| shape | 性能比 (CANN/hybrid) |
|---|---|
| P1 | 0.82 |
| P2 | 0.91 |
| P3 | 0.88 |
| P4 | 0.91 |
| P5 | 1.00 |
| P6 | 0.90 |
| P7 | 0.95 |
| P8 | 0.91 |

## 6. 产物

- `runs/p44-develop/sources/`：hybrid_p1ident.py、hybrid_p1ident2.py、hybrid_allfused.py
- `runs/p44-develop/raw/`：P1 恒等日志、P4/P5 融合日志、msprof 日志与
  `P2-diag-opbasicinfo.csv`
