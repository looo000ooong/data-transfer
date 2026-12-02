# p50 轮次：保留打包 lengths，隔离选择器

来源：`todo/p50/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4`（部分复测用 5）。

## 1. 结论先行

1. **`p48_control` P1–P8 独立精度全过**，仍是基准。
2. **`p50_packed_guard` P2/P3 精度通过**：P2 236.47 µs（control 237.14，
   −0.29%，在噪声内）；P2/P3 边界（0/1、63/64/65、511/512/513、575/576/577、
   1023/1024/1025、2047/2048，含原地更新）全过。
3. **`p50_hist_register` P1–P8 精度全过**，P2/P3 有实质收益：
   - P2 237.21 → **230.67 µs（−2.76%）**；
   - P3 456.73 → **440.10 µs（−3.64%）**；
   - 其余用例在噪声内。
4. **4B lengths 失败不是行映射问题**：`f31c019d` 的 P3 ASC 中
   `cl_pack` 索引含 `sid*64`，`out_idx`/`out_val` 索引含 `sid*512`，
   与 WSL `b1950fcb` 的「两路 AIV 处理相邻行」一致。p49 的 4B 变体问题
   在短搬运或同步，而不是行所有权。
5. **P3 InstrTimeline**：`main_kernel, mix, 474.08 µs, 28 blocks, 56 mix`；
   指令时间占比 VF 22.6%、WAIT_FLAG 10.3%、GET_BUF 9.1%、RLS_BUF 8.0%、
   SET_FLAG 7.7%、MMAD 5.1%、MOV_OUT_TO_UB 5.1%。部分通道触发
   1024 条/pipe 上限并报 data loss。
6. **设备 trace**：P4 busy 5.0 / span 75.0 µs；P5 9.0 / 74.0；
   P6 16.9 / 127.8（topk 单段 10.63）；P8 16.5 / 91.8（topk 10.71）。
7. **本轮设备争用明显**：P4 墙钟 34–48 µs（p49 为 21.3），CANN 也涨到
   19.96–30.75 µs；P4 的比值不可用，P6 首轮 42 µs 复测回到 23.9。

## 2. 精度

| 变体 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P2/P3 边界 |
|---|---|---|---|---|---|---|---|---|---|
| p48_control | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p50_packed_guard | pass | pass | pass | — | — | — | — | — | pass |
| p50_hist_register | pass | pass | pass | pass | pass | pass | pass | pass | pass |

- P2 guard 首次与 P2 control edge 首次为设备 507035，改设备 5 后通过。

## 3. 计时（p50，µs）

| case | p48_control | p50_hist_register | CANN | 性能比（CANN/hist） |
|---|---|---|---|---|
| P1 | 14.55 | 14.65 | 21.87 | 1.49 |
| P2 | 237.21 | **230.67** | 217.88 | 0.944 |
| P3 | 456.73 | **440.10** | 395.76 | 0.899 |
| P4 | 34.37 / 48.32* | 33.97 / 48.05* | 19.96 / 30.75* | 不可用（争用） |
| P5 | 23.91 | 24.40 | 21.05 | 0.863 |
| P6 | 42.39 / 23.91* | 41.97 / 23.91* | 19.96 / 29.00* | 1.21（复测） |
| P7 | 21.78 | 21.77 | 20.04 | 0.921 |
| P8 | 21.94 | 21.83 | 19.82 | 0.908 |

- `*` 为设备争用下的复测；P6 复测回到 p49 水平，P4 两轮都受争用影响。
- guard 的 P2 计时 236.47 vs control 237.14，收益在噪声内。

## 4. ASC 证据（`f31c019d`）

- 行映射（`p50_packed_instr-P3.asc`）：
  - `cl_pack[(w_2*14336 + block_idx*512 + slot_1*256 + rnd_1*128 + sid*64)]`
  - `out_idx[(w_2*114688 + block_idx*4096 + slot_1*2048 + rnd_1*1024 + sid*512)]`
  - 两路 AIV 的 `sid*64` / `sid*512` 对应相邻行，与 WSL `b1950fcb` 一致。
- hist 融合（`p50_hist_register-P3.asc`）：`main_kernel_simd_vf_5` 内
  `vdiv`（行 85）与 `chistv2`（行 98）同 VF，扫描循环用
  `vmul(x, inv)`（行 94）；第一遍直方图不再出现 `vmuls(x, UB[scale])`。

## 5. 设备 trace（`p50_hist_register`）

| case | busy (µs) | span (µs) | 融合核 (µs) | topk 单段 (µs) | topk 起点 (µs) |
|---|---|---|---|---|---|
| P4 | 5.0 | 75.0 | 2.72 / 2.69 | 2.68 | 72.58 |
| P5 | 9.0 | 74.0 | 6.22 / 6.20 | 3.20 | 70.39 |
| P6 | 16.9 | 127.8 | 6.29 / 6.26 | 10.63 | 117.17 |
| P8 | 16.5 | 91.8 | 5.82 / 5.79 | 10.71 | 81.12 |

- 每个 call 固定 3 个 `main_kernel`：AIC/AIV 融合核 + 独立 topk。
- 长 decode 的 topk 单段 10.6–10.7 µs；墙钟差主要是 launch 间隔。

## 6. 产物

- `runs/p50-develop/sources/`：p48_control.py、p50_packed_guard.py、
  p50_hist_register.py、p50_packed_instr.py
- `runs/p50-develop/raw/`：P1–P8 日志、P2/P3 guard 与边界复测、
  P3 InstrTimeline OpBasicInfo、两份 P3 ASC、progress.txt
