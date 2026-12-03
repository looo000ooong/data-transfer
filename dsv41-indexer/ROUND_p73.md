# p73 轮次：用可见长度驱动 score 流水

来源：`todo/p73/README.md`（用户提供）。工作机 162，TileLang `f31c019d`，
`ASCEND_RT_VISIBLE_DEVICES=4/5/6/7`。对照 `p70_p2_n256_stage3`，两个候选：

- `p73_visible_loop`：每个四行组开头算一次 `group_max`，score 循环只跑
  `min(nt, ceil(max(0, group_max)/256))` 步，去掉逐 tile 长度比较与分支；
- `p73_visible_offset`：在相同动态循环上启用 `enable_offset`。

## 1. 结论先行

1. **两候选精度与语义全过**：P1–P8 全过；P3/P2 edge（含全零组、
   只有最后一行有效、255/256/257、511/512/513、2047/2048、原地更新）全过。
2. **`p73_visible_loop` 中性**：
   - P3 419.59 → 419.56（−0.01%）；复测 420.23 → 419.81（−0.10%）；
   - P2 218.96 → **220.86（+0.87%）**；复测 218.58 → **220.79（+1.01%）**。
3. **`p73_visible_offset` 回退**：
   - P3 422.03（+0.58%）；复测 422.54（+0.55%）；
   - P2 **260.39（+18.9%）**；复测 **260.72（+19.3%）**。
4. **ASC 确认改写生效**：
   - loop：`for kt < min(8, ceildiv(max(0, group_max), 256))`，K DMA 在循环体
     开头、两次 GEMM 保留；
   - offset：`for kt < visible_tiles + 2`，先发 K[kt] 的 DMA，再算 K[kt−1]
     的一路 GEMM，另一路仍用 K[kt]；lowering 对 `k_l1`、`acc`、`lg`
     报 non-affine 版本计算告警。
5. **结论：两候选都不晋升，保留 `p70_p2_n256_stage3`。**
   去掉逐 tile 分支没有兑现收益；offset 的变长循环破坏了缓冲版本计算。

## 2. 精度与语义

| 版本 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P3 edge | P2 edge |
|---|---|---|---|---|---|---|---|---|---|---|
| p70_p2_n256_stage3 | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p73_visible_loop | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| p73_visible_offset | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## 3. 计时（µs，同轮 validate，p50）

| case | base | visible_loop | 变化 | visible_offset | 变化 | CANN |
|---|---|---|---|---|---|---|
| P1 | 14.49 | 14.47 | −0.1% | 14.49 | 0.0% | 18.38 |
| P2 | 218.96 | 220.86 | +0.87% | **260.39** | **+18.9%** | 217.21 |
| P3 | 419.59 | 419.56 | −0.01% | 422.03 | +0.58% | 398.77 |
| P4 | 19.39 | 19.36 | −0.2% | 19.55 | +0.8% | 19.36 |
| P5 | 19.08 | 19.00 | −0.4% | 19.20 | +0.6% | 17.72 |
| P6 | 19.28 | 19.21 | −0.4% | 19.09 | −1.0% | 19.89 |
| P7 | 19.18 | 19.12 | −0.3% | 19.29 | +0.6% | 20.77 |
| P8 | 19.27 | 19.19 | −0.4% | 19.11 | −0.8% | 20.17 |

- P3 复测（设备 7）：base 420.23、loop 419.81、offset 422.54；CANN 399.84。
- P2 复测：base 218.58、loop 220.79、offset 260.72；CANN 218.05。
- P3 首轮复测在设备 4/5 各遇一次 507035（输入准备阶段），设备 7 通过。

## 4. 生成代码

- `loop-P3.asc`（33882 B）：
  `visible_tiles = min(8, ((max(0, group_max) + 255) >> 8))`，
  `for kt < visible_tiles`；K DMA 在循环体开头，两次 `ascend_gemm_l1` 保留。
- `offset-P3.asc`（34171 B）：
  `for kt < visible_tiles + 2`；`kt < visible_tiles` 时先发 K[kt] 的
  `asc_copy_gm2l1_nd2nz`，随后 `kt <= visible_tiles && 1 <= kt` 计算
  K[kt−1] 的一路 GEMM，第二路仍用 K[kt]。
- `loop-P2.asc` 32007 B、`offset-P2.asc` 31708 B，结构相同。
- offset 的 lowering 告警：`k_l1`、`acc`、`lg` 的迭代缓冲版本计算
  使用 non-affine loop nest（P2/P3 均有）。

## 5. 判读

- 去掉逐 tile 长度比较没有带来 P3 收益（−0.01%/−0.10%），P2 反而 +1%。
  说明该分支和地址边界保护不是当前空泡的主因。
- offset 版确实改变了发射顺序，但变长循环让编译器无法做仿射的缓冲版本
  计算，P2 回退约 19%，P3 也小幅回退；与 p67/p68 的预取回退方向一致。
- 按 README，P3 没有稳定收益，因此本轮未追加 PMU 对照；p72 的
  “差距在 MTE2 覆盖” 结论不变。
- 下一步不应继续在变长循环上做 offset；若仍要减少空泡，需要保持
  固定上界与可仿射的缓冲版本，再找发射/等待点。

## 6. 产物

- `runs/p73-develop/sources/`：p70_p2_n256_stage3.py、p73_visible_loop.py、
  p73_visible_offset.py
- `runs/p73-develop/raw/`：P1–P8 日志（含 CANN）、P3 两轮复测、
  P2 复测、P3/P2 edge、四份 ASC、lowering 日志、build 日志与进度
- `RESULT.md`、`summary.json`
