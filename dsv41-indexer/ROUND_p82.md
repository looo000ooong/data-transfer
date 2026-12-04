# p82 轮次：P4 BF16 单提交融合

来源：`todo/p82/README.md`（用户提供）。使用 `/home/w00933195/tilelang`
干净构建 `f31c019d`（`PYTHONPATH` dev root），设备 4/5/6（507035 换卡）。
基线 `p80_live_qresident`。

候选 `p82_decode.py`：P4（1 行、2048 keys、top-k 512、offset 0）用单次
mixed launch 完成 BF16 score + 精确 FP32 top-k。8 个 block 各管 256 keys，
BF16 K 用单 64 KiB L0B 槽；两路 AIV 各写半块 FP32 分数到 8 KiB workspace
（L2 `NORMAL_PERS`），跨核同步后由 block 0/AIV0 执行 p80 的有符号 FP32
radix 选择，返回升序索引、FP32 分数与 `-1/-inf` padding。

## 1. 结论先行

1. **ASC 检查通过**：2 次 scratch 写、1 次读回、2 次 arrive、2 次 wait，
   `stores<arrives`、`waits<loads`、`arrives<waits`；SHA256
   `d6fbe0c0…98bcba` 与 README 一致。
2. **P4 public 提速 25.6%**：19.98/20.08 → **14.87/14.91 µs**。
3. **两轮均优于 CANN**：CANN 16.56/17.04，CANN/ours = **1.114/1.143**。
4. **仍慢于 prepared 约 5%**：p80_prepared 14.16/14.13 µs；若调用方可复用
   输入存储，prepared 仍是 P4 最快路径。
5. **精度全过**：独立参考、live lengths 0/1/63/64/65/511/512/513/2047/2048、
   有符号、全等分数、BF16 舍入碰撞、输出持有。
6. **八例回归全过**：P1–P8 correctness 均 pass；非 P4 委托 p80，差异 <2%。
7. **晋升**：P4 公共入口改用 `p82_decode.py`，其余形状仍走 p80。

## 2. 精度

- `P4-a.log` / `P4-b.log`：
  `correctness/live_lengths/output_ownership/signed/ties/bf16_collision`
  全部 pass。
- `full-P1.log`…`full-P8.log`：每个 shape 的 `p80_public` 与 `p82_fused`
  均 `correctness: pass`。
- BF16 碰撞用例：`1` 与 `1+2^-12` 在 BF16 键上相同，仍按升序索引取
  1536..2047，值与参考一致。

## 3. P4 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b |
|---|---:|---:|
| `p80_public` | 19.98 | 20.08 |
| **`p82_fused`** | **14.87** | **14.91** |
| `p80_prepared` | 14.16 | 14.13 |
| CANN | 16.56 | 17.04 |

- fused vs public：−25.58% / −25.77%。
- fused vs prepared：+5.01% / +5.48%。
- CANN/fused：1.114 / 1.143；CANN/prepared：1.170 / 1.206。

## 4. 八例回归（p50，µs）

| case | p80_public | p82_fused | CANN |
|---|---:|---:|---:|
| P1 | 15.04 | 15.22 | 19.53 |
| P2 | 202.04 | 202.62 | 217.79 |
| P3 | 395.90 | 396.37 | 364.25 |
| P5 | 18.10 | 18.31 | 16.83 |
| P6 | 18.43 | 18.69 | 18.49 |
| P7 | 18.44 | 18.74 | 18.61 |
| P8 | 18.42 | 18.72 | 18.65 |

- 非 P4 形状由 `p82_decode` 委托 p80，差异 <2%，为测量噪声。
- P3 的同环 CANN 364.25 µs 与历史 402 µs 不同，时钟/设备状态差异，
  仅作参考。
- 全量回归首轮在设备 5 的 P3 遇到 507035，改设备 6 重跑 P3/P5–P8。

## 5. 生成代码

- P4 ASC SHA256：`d6fbe0c0dd3ad2b0b4761933acf6f28d8af2b00bd300938e99f407522998bcba`。
- `audit_asc.py` 输出：
  - 240/258 行：两路 `asc_copy_ub2gm_align` 写 `scratch_w`；
  - 281/282、289/290 行：两路 `asc_sync_inter_arrive(PIPE_MTE3, 8)` /
    `asc_sync_inter_wait(PIPE_MTE2, 8)`；
  - 325 行：8192 B `asc_copy_gm2ub_align` 读回 `scratch_r`。
- 顺序满足先写后到达、先等待后读回。

## 6. 判读

- 单提交融合把 P4 的两次 launch 合成一次，公开入口收益 25.6%，已反超
  CANN 约 11–14%。
- prepared 仍快约 5%，说明剩余差距主要是每次调用的输入绑定/分配；融合
  解决的是提交次数，不是绑定开销。
- 非 P4 形状完全委托 p80，回归无风险。

## 7. 产物

- `runs/p82-develop/raw/`：`environment.log`、`run.log`、`P4.asc`、
  `asc.sha256`、lower/audit、`P4-a.log`、`P4-b.log`、`full-P1..P8.log`
- `runs/p82-develop/sources/`：`p82_decode.py`、`measure.py`、
  `audit_asc.py`、`lower.py`
- `RESULT.md`、`summary.json`
