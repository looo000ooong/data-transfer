# p76 轮次：整数排序键修复有符号 prefill top-k

来源：`todo/p76/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` 指向 dev root），设备 4。对照源码为
`p70_p2_n256_stage3`，候选 `p76_exact_radix` 只改 P2/P3 的 top-k。

构建记录（`raw/build.log`）：

- TileLang：`/home/w00933195/tilelang/tilelang/__init__.py`，HEAD `f31c019d…`；
- 实际加载 `build/lib/libtilelang.so`，sha256 `4efe0a63…`；
- `libtvm_compiler.so` sha256 `466159c3…`；
- 设备：Ascend950PR（A310-50-C00MM304A1，NPU 9579，health OK）。

## 1. 结论先行

1. **有符号正确性修复成立**：P2/P3 的全负、正负混合、全零、近并列、
   变长（1024/1025/513/2048/511）行均与精确 Torch 秩一致；索引在
   `[0, visible)`、严格递增、值与精确分数逐位相等、padding 为 `-1`/`-inf`。
2. **性能回退**：P3 两轮 p50 为 490.78 / 488.28 µs，对照 447.20 / 448.72 µs，
   **+9.7% / +8.8%**。
3. P3 两轮独立参考 validate 均 pass。
4. 生成代码 P2/P3 ASC sha256 与 README 预验证完全一致，可见六轮整数键
   histogram。
5. 精度通过但无稳定收益，未跑 `--full`。
6. **候选不晋升，当前最优仍为 `p70_p2_n256_stage3`；**
   有符号正确性方案保留为比较依据。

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
| P3-a | 447.20 | 490.78 | +9.7% | 372.29 | 1.201 | 1.318 |
| P3-b | 448.72 | 488.28 | +8.8% | 372.52 | 1.205 | 1.311 |

两轮顺序对调（P3-a 先 base，P3-b 先 candidate），结论一致。
P3-b 首次尝试在输入准备阶段遇到瞬时 NPU 设备错误 507035；设备 health 仍为
OK，同卡重跑成功，非候选代码问题。

## 4. 生成代码

- P2 ASC sha256 `53b8622…d65e1b3`、P3 ASC sha256 `0fb445f…ebfe38e`，
  与 README 的 WSL 预验证一致。
- P2/P3 ASC 均含六轮整数键 histogram（`chistv2`）。
- 候选把 FP32 分数编码为单调 `uint32` 键（`+0`/`-0` 同键），每轮把低于
  当前前缀的键计入桶 0、高于的计入桶 127，数字占 1–64 桶；六轮共用全局秩；
  最后按阈值与并列计数从原行读回原始分数。

## 5. 判读

- 整数排序键方案在实卡上正确修复了 p75 确认的全负分数越界，说明
  `vcvt`/`chistv2`/`vcadd` 的整数分桶语义可用，且能省掉行最大值、浮点除法
  与候选压缩。
- 但六轮 histogram 的额外开销超过省下的部分，P3 稳定慢约 8.8–9.7%；
  两轮顺序对调一致，不是测量噪声。
- 当前最优仍为 `p70_p2_n256_stage3`；性能比 P3 约 0.889、P2 约 0.907
  （同环 paired-CANN）。

## 6. 产物

- `runs/p76-develop/raw/`：`build.log`、P2/P3 ASC、lowering 日志、
  P2/P3 signed 日志、P3-a/P3-b、`sources.sha256`
- `runs/p76-develop/sources/`：`p70_p2_n256_stage3.py`、`p76_exact_radix.py`
- `RESULT.md`、`summary.json`
