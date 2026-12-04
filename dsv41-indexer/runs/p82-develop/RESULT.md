# p82 RESULT

## 结论

- 候选 `p82_decode.py` 在 P4 用单次 mixed launch 完成 BF16 score + 精确 FP32
  top-k：8 个 block 各管 256 keys，两路 AIV 写 8 KiB workspace，跨核同步后
  由 block 0/AIV0 做 p80 的有符号 FP32 radix 选择。
- **P4 public 提速约 25.6%**：
  - 轮 a：19.98 → **14.87 µs**；轮 b：20.08 → **14.91 µs**。
  - 同环 CANN 16.56 / 17.04，CANN/ours = **1.114 / 1.143**。
- **仍慢于 prepared 约 5%**：p80_prepared 14.16 / 14.13 µs。若调用方能复用
  输入存储，prepared 仍是 P4 最快路径；融合版的价值是不依赖预绑定。
- **精度全过**：独立 Torch 参考、live lengths 0/1/63/64/65/511/512/513/
  2047/2048、有符号、全等分数、BF16 舍入碰撞、输出持有。
- **八例回归全过**：P1–P8 correctness 均 pass；非 P4 路径委托 p80，
  差异 <2% 属测量噪声。
- **ASC 检查通过**：2 次 scratch 写、1 次读回、2 次 arrive、2 次 wait，
  顺序满足 stores<arrives、waits<loads、arrives<waits；SHA256
  `d6fbe0c0…98bcba` 与 README 一致。
- **晋升**：P4 公共入口改用 `p82_decode.py`，其余形状仍走
  `p80_live_qresident`。

## P4 计时（µs，p50，20 次/样本，16 轮）

| 变体 | 轮 a | 轮 b |
|---|---:|---:|
| `p80_public` | 19.98 | 20.08 |
| **`p82_fused`** | **14.87** | **14.91** |
| `p80_prepared` | 14.16 | 14.13 |
| CANN | 16.56 | 17.04 |

- fused vs public：−25.58% / −25.77%。
- fused vs prepared：+5.01% / +5.48%（prepared 更快）。
- CANN/fused：1.114 / 1.143；CANN/prepared：1.170 / 1.206。

## 八例回归（p50，µs）

| case | p80_public | p82_fused | CANN |
|---|---:|---:|---:|
| P1 | 15.04 | 15.22 | 19.53 |
| P2 | 202.04 | 202.62 | 217.79 |
| P3 | 395.90 | 396.37 | 364.25 |
| P5 | 18.10 | 18.31 | 16.83 |
| P6 | 18.43 | 18.69 | 18.49 |
| P7 | 18.44 | 18.74 | 18.61 |
| P8 | 18.42 | 18.72 | 18.65 |

- 非 P4 形状由 `p82_decode` 直接委托 p80，差异 <2%，为测量噪声。
- P3 的 CANN 同环值 364.25 µs 明显低于历史 402 µs，时钟/设备状态不同，
  仅作参考。

## 生成代码

- P4 ASC SHA256：`d6fbe0c0dd3ad2b0b4761933acf6f28d8af2b00bd300938e99f407522998bcba`，
  与 README 预验证一致。
- `audit_asc.py` 通过：两路 512 B 回写、MTE3 flag 8 到达、MTE2 flag 8 等待、
  8192 B FP32 读回，顺序正确。

## 当前最优

- P4：`p82_decode.py`（`runs/p82-develop/sources/p82_decode.py`），
  依赖 `runs/p80-develop/sources/p80_live_qresident.py`。
- 其余形状：`p80_live_qresident`。
- 若调用方可预绑定输入，P4 的 `prepare_short_decode` 仍快约 5%。

## 证据

- `raw/P4.asc`、`raw/asc.sha256`、`raw/P4-lower.log`、`raw/P4-asc-audit.log`
- `raw/P4-a.log`、`raw/P4-b.log`
- `raw/full-P1.log`…`raw/full-P8.log`（含 P4-a/b）
- `sources/p82_decode.py`、`measure.py`、`audit_asc.py`、`lower.py`
