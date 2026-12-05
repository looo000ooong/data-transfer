# p93 轮次：P7 分配开销与分片就绪

来源：`todo/p93/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

## 1. 结论先行

1. 本轮只做开销拆分，不新增候选、不晋升。同一进程内配对比较
   `current_public`/`current_bound`、`p92_public`/`p92_reuse_work`/
   `p92_bound` 与 CANN。
2. **当前两提交 kernel 的公开→预分配只省约 0.55 µs**：
   current_public 18.04/18.13 → current_bound 17.49/17.57
   （−3.0%/−3.1%）。
3. **p92 整核的公开→复用工作区省约 2.4–2.5 µs**：
   p92_public 17.87/17.94 → p92_reuse_work 15.50/15.43
   （−13.2%/−14.0%）；再预分配输出只再省约 0.14 µs。
4. **复用工作区后 p92 明显领先**：p92_reuse_work 15.50/15.43 µs，
   比 current_public 快 **14.1%/14.9%**，比 CANN（18.02/18.57）快
   **16.2%/20.4%**（CANN/ours 1.162/1.204）。
5. **p92 公开入口本身已略快于当前**：p92_public 17.87/17.94 vs
   current_public 18.04/18.13（−0.95%/−1.05%），但差异在噪声边缘。
6. **PMU**：当前两 kernel 设备任务 9.00+11.42=20.42 µs，p92 单核
   17.72 µs（−2.70）；AIV vec 10.04→8.36，MTE2 6.88→4.74，
   Fixpipe 0.54→4.19。p92 把 top-k 的 8.6 µs 向量工作并入 score 提交。
7. **与 p92 轮的差异**：p92 轮测得 p92_integrated 21.04/21.11，本轮
   p92_public 17.87/17.94。p92 轮样本本身稳定（无离群），差异更可能
   来自设备状态/同进程共存 kernel；本轮的同一进程五路配对是开销拆分
   的可靠依据。p92 的公开路径仍不晋升，但“复用工作区”路径值得下一轮
   正式化。

## 2. 精度

- `P7-a.log`/`P7-b.log`：五路 current_public、current_bound、
  p92_public、p92_reuse_work、p92_bound 与 CANN 全部
  `correctness: pass`、`live_lengths: pass`（32768 与 30001）。
- `p92_reuse_work` `output_ownership: pass`：每次返回新输出，旧输出
  内容保持不变。
- ASC sha `cffed726…7440a`，与 p92 README 一致；Handoff 8/9 顺序
  与 p92 相同。

## 3. 计时（µs，p50 / p90，20 次/样本，16 轮）

| 路径 | 轮 a p50 | 轮 b p50 | 轮 a p90 | 轮 b p90 |
|---|---:|---:|---:|---:|
| current_public | 18.04 | 18.13 | 18.12 | 18.45 |
| current_bound | 17.49 | 17.57 | 17.65 | 17.82 |
| p92_public | 17.87 | 17.94 | 18.21 | 18.63 |
| p92_reuse_work | **15.50** | **15.43** | 15.63 | 15.52 |
| p92_bound | **15.37** | **15.29** | 15.54 | 15.37 |
| CANN | 18.02 | 18.57 | 18.41 | 19.60 |

- current public→bound：−3.0%/−3.1%（约 0.55 µs）。
- p92 public→reuse_work：−13.2%/−14.0%（约 2.4–2.5 µs）；
  reuse_work→bound：−0.9%（约 0.14 µs）。
- p92_reuse_work 相对 current_public：−14.1%/−14.9%；
  相对 CANN：CANN/ours 1.162/1.204。
- p92_public 相对 current_public：−0.95%/−1.05%。

## 4. PMU（`main_kernel`，设备 5，1650 MHz）

| 路径 | task µs | Cube | Fixpipe | MTE2 | AIV Vec | AIV time |
|---|---:|---:|---:|---:|---:|---:|
| current score | 9.00 | 0.78 | 0.54 | 5.75 | 1.40 | 8.13 |
| current topk | 11.42 | — | — | 1.13 | 8.64 | 10.82 |
| current 合计 | **20.42** | 0.78 | 0.54 | 6.88 | 10.04 | — |
| p92 单核 | **17.72** | 0.62 | 4.19 | 4.74 | 8.36 | 17.07 |

- p92 单核比当前两 kernel 少 2.70 µs；AIV vec −1.68、MTE2 −2.14，
  Fixpipe +3.66。
- 当前 score 的 `GM_to_L1` 每块 360.1 KB；p92 每块 264.3 KB。
- PMU 的 task 比墙钟高约 2.4–2.9 µs（replay 开销），只用于相对比较。
- 当前 topk 单核 `GM_to_UB`/`UB_to_GM` 各 128.4 KB，是 p92 融合后
  省掉的独立一遍。

## 5. 分片就绪

- README 已确认 `GetCrossCoreSyncScope` 只支持 0/1/2/4 四种作用域，
  `EmitCrossCoreSync_` 没有任意多 block 的参与核掩码；p92 每个逻辑
  分片由多个 mixed block 供数，单改 flag ID 无法把全局等待变成
  8 个分片内等待。
- 本轮预分配后 p92 已明显快于当前（15.3–15.5 vs 17.5–18.1），因此
  不需要先改 score 归属；优先把“复用工作区”做成公开路径，再评估
  分片内等待。

## 6. 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`

## 7. 产物

- `runs/p93-develop/raw/`：环境、lower、P7 两轮、p92 ASC、
  PMU 日志与三组 CSV（current score/topk、p92）
- `runs/p93-develop/sources/p92_long_radix8.py`、`measure.py`
- `RESULT.md`、`summary.json`
