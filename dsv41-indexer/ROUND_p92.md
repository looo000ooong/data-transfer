# p92 轮次：长 decode 的 4×8-bit 精确选择

来源：`todo/p92/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 5。

## 1. 结论先行

1. `p92_long_radix8` 在 p91 的八分片拓扑和数值接口下，把局部 top-k 与
   归并改成四轮 8 位直方图（每轮 BIN0/BIN1 处理 256 桶），最后一轮直接
   算并列配额，去掉 p91 的整行严格大于阈值计数扫描；保留 32 位精确键、
   原始 FP32 值、动态长度、较小索引优先和升序输出。
2. **4K 单独对照明显变快**：p50 随机 6.074→**5.296**（−12.8%）、
   近分 6.018→**5.049**（−16.1%）、全零并列 5.968→**4.709**（−21.1%）；
   精度全过。
3. **整核收益不足，不晋升**：P7 两轮反序 p92 21.04/21.11 µs，
   p91 20.78/21.08，current 18.74/18.66，CANN 17.76/18.55。
   p92 相对 current 慢 **12.3%/13.1%**，相对 p91 仅 +1.2%/+0.2%。
4. 选择器变快被完全隐藏：p92 的 4K selector 比 p91 快 0.7–1.3 µs，
   但整核没有下降，说明关键路径不在选择器，而在分片 score 与两道
   跨核交接。
5. **ASC 与 README 预验证一致**：整核 `cffed726…`；4K p91
   `fc6d8a1c…`、p92 `d6970a0c…`。两道交接的写回、到达、等待、读回
   顺序均正确。
6. 按 README 不跑 `--full`；P6–P8 继续沿用 p90 完整入口。

## 2. 精度

- `cpu-radix8.log`：8 位 radix 截断与精确配额通过（边界 bin、全零、
  近分、随机、visible 513/575/1025/2047/4095/4096）。
- `4K-paired.log`：p91/p92 在 random、near_ties、ties 三组 4K 输入上
  索引与 FP32 值全过。
- `P7-a.log`：current、p91、p92_integrated `correctness: pass`；
  `live_lengths: pass`、`output_ownership: pass`、`ties: pass`、
  `signed: pass`；分片边界 4095/4096/4097 与 32767/32768 通过。
- `P7-b.log`：反序复测三版精度全过。

## 3. 4K 单独对照（µs，p50 / p90，30 次/样本，16 轮）

| 输入 | p91 p50 | p92 p50 | 差 | p91 p90 | p92 p90 |
|---|---:|---:|---:|---:|---:|
| random | 6.074 | **5.296** | −12.8% | 6.436 | 5.560 |
| near_ties | 6.018 | **5.049** | −16.1% | 6.075 | 5.273 |
| ties | 5.968 | **4.709** | −21.1% | 6.011 | 4.769 |

- 4K selector ASC：p91 12347 B、p92 12051 B。

## 4. P7 完整入口（µs，p50 / p90，20 次/样本，16 轮）

| 轮 | current | p91 | p92 | CANN |
|---|---:|---:|---:|---:|
| a p50 | 18.74 | 20.78 | 21.04 | 17.76 |
| a p90 | 18.96 | 23.19 | 25.58 | 18.44 |
| b p50 | 18.66 | 21.08 | 21.11 | 18.55 |
| b p90 | 18.83 | 21.30 | 21.29 | 18.94 |

- p92 相对 current：+12.3%/+13.1%；相对 p91：+1.2%/+0.2%。
- CANN/ours：0.844/0.878。
- 两轮反序方向一致，p92 与 p91 的整核差异在噪声内。

## 5. 交接与工作区

- Handoff 8（score→选择）：写回 [633, 652]，到达 [671]，等待 [674]，
  读回 [699, 789]（零基）。
- Handoff 9（候选→归并）：写回 [796, 797, 826, 830]，到达 [835]，
  等待 [838]，读回 [883, 884]。
- 工作区字节：`scores_w`/`scores_r` 各 32768×FP32 = **128 KiB**；
  `cand_iw`/`cand_vw` 各 8×512 = **16 KiB**；
  `cand_ir`/`cand_vr` 各 4096 = **16 KiB**。每次调用交接流量约
  **320 KiB**。
- 选择器已在 4K 上省 0.7–1.3 µs，整核无收益，说明它被 score 阶段
  掩盖；下一步应压交接字节（窄候选工作区）或分片 score 拓扑，而不是
  继续改选择算法。

## 6. 生成代码

| 项 | SHA256 |
|---|---|
| `p92_long_radix8.py` | `6bd313110e659ff04e4a1a19c0f7fe3b04ca5bf4e14524195f61cda1dd42be19` |
| `p91_long_sharded.py` | `3d734c7e6c9c03d34decc11dc096bb25416f52b0a975ebab510a3fd5859d27ae` |
| `P7.asc` | `cffed726789360b38dc182bb10a1a8727bd96ed95929ffaad6abfd7c1397440a` |
| `4K-p91_long_sharded.asc` | `fc6d8a1c94ce803a77675a803130a294004036604c7ba21096ffcdf9cd407684` |
| `4K-p92_long_radix8.asc` | `d6970a0c936c16a4c21294279c86e6e64720c32ceacf4e57c8ded56bbae2c07e` |
| `todo/p92/indexer_fwd_v41.py` | `63d09a7f9493808bc140dd37e9dd9af66ab32b2ba14097063244c58b0776000b` |

- 整核 ASC 与 README 预验证一致。

## 7. 当前最优

- P3：`p90_radix7`（经 `runs/p90-develop/indexer_fwd_v41.py`）
- P5：`p83_decode.py`
- P4：`p82_decode.py`
- 其余（含 P6–P8）：`p80_live_qresident.py`

## 8. 产物

- `runs/p92-develop/raw/`：环境、CPU 检查、lower、4K 对照、P7 两轮、
  三份 ASC 与哈希
- `runs/p92-develop/sources/`：`p91_long_sharded.py`、`p92_long_radix8.py`
- `runs/p92-develop/indexer_fwd_v41.py`
- `RESULT.md`、`summary.json`
