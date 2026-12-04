# p77 轮次：有符号和全零行保留精确 top-k

来源：`todo/p77/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` 指向 dev root），设备 4。对照源码为
`p70_p2_n256_stage3`，候选 `p77_signed_fallback` 只改 P2/P3 top-k 的行分流。

构建记录（`raw/build.log`）：

- TileLang：`/home/w00933195/tilelang/tilelang/__init__.py`，HEAD `f31c019d…`；
- 实际加载 `build/lib/libtilelang.so`，sha256 `4efe0a63…`；
- `libtvm_compiler.so` sha256 `466159c3…`；
- 设备：Ascend950PR（A310-50-C00MM304A1，NPU 9579，health OK）。

## 1. 结论先行

1. **按行分流保留修复**：P2/P3 的全负、正负混合、全零、近并列、变长行均与
   精确 Torch 秩一致；P3 两轮 validate 均 pass。
2. **性能仍回退**：P3 两轮 p50 为 470.84 / 469.09 µs，对照 447.41 / 448.16 µs，
   **+5.2% / +4.7%**。
3. 生成代码 P2/P3 ASC sha256 与 README 预验证一致，可见 `vcmin` 权重检查、
   按行选择分支与精确 histogram。
4. 延迟未达“与原版持平或更低”的晋升门槛，未跑 `--full`。
5. **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；**
   按行分流的有符号修复保留为正确性方案。

## 2. 正确性（有符号用例）

- `check_signed.py` P3：通过。覆盖 row0 全负（1024 可见）、row1 正负混合
  （1025）、row2 全零（513）、row3 近并列（2048）、row4 变长（511）。
- `check_signed.py` P2：同型用例通过。
- 断言含：索引范围、严格递增、值精确相等、排序后与 `scores.topk` 一致、
  padding 索引 `-1`、padding 值 `-inf`。
- P3 两轮 validate 均 `correctness: pass`。

## 3. 计时（µs，同轮 validate，p50，paired-CANN）

| round | base | candidate | 变化 | CANN | base/CANN | cand/CANN |
|---|---:|---:|---:|---:|---:|---:|
| P3-a | 447.41 | 470.84 | +5.2% | 372.64 | 1.201 | 1.264 |
| P3-b | 448.16 | 469.09 | +4.7% | 375.29 | 1.194 | 1.250 |

两轮顺序对调（P3-a 先 base，P3-b 先 candidate），结论一致。

## 4. 生成代码

- P2 ASC sha256 `8c8fe50…ec1a`、P3 ASC sha256 `9b98c3c…19f8`，
  与 README 的 WSL 预验证一致。
- 候选在行最大值扫描后读取该 query 的 32 个头权重，用 `vcmin` 检查是否含负
  权重，并结合行最大值 ≤0 生成按行的 `exact_ub` 守卫；命中时走 p76 精确
  排序键 selector，否则沿用原选择器与输出顺序。
- P3 K L1 保留 `%3`，Fixpipe 交接槽轮转保留。

## 5. 判读

- 按行分流确实把 p76 的精确选择器限制在需要它的行，正确性完全保留。
- 但每行都新增权重读取、`vcmin` 守卫、分支与两套选择器代码，
  在普通（非负）行上仍带来约 4.7–5.2% 的固定开销，未达到持平。
- 当前最优仍为 `p70_p2_n256_stage3`；性能比 P3 约 0.889、P2 约 0.907
  （同环 paired-CANN）。

## 6. 产物

- `runs/p77-develop/raw/`：`build.log`、P2/P3 ASC、lowering 日志、
  P2/P3 signed 日志、P3-a/P3-b、`sources.sha256`
- `runs/p77-develop/sources/`：`p70_p2_n256_stage3.py`、`p77_signed_fallback.py`
- `RESULT.md`、`summary.json`
