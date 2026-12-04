# p81 RESULT

## 结论

- **原接口 P4/P5：提前绑定输入（`prepare_short_decode`）收益稳定且显著**
  - P4：public 18.07 µs → prepared **15.32 µs（−15.2%）**，CANN 16.48；
    CANN/ours 从 0.912 提升到 **1.076**。
  - P5：public 17.86 µs → prepared **14.33 µs（−19.8%）**，CANN 16.34；
    CANN/ours 从 0.915 提升到 **1.140**。
  - 正确性、输出所有权、live lengths 均 pass。
  - 该收益的前提是调用方复用同一组输入存储；若每步重新分配/拷贝则拿不到。
- **PR33 decode：P4 受启动开销限制，P5 才看得出 dtype 差异**
  - P4（batch=1，8 个 block）：fp8_native 7.12、fp8_tile256 7.11、
    bf16_tile256 7.10 µs，三者几乎相同；task duration 仅 4.0/4.7 µs。
  - P5（batch=16，28 个 block）：fp8_native 7.85、fp8_tile256 7.50、
    bf16_tile256 **9.61 µs**；BF16 比 FP8 慢 **22.5%/28.2%**。
  - 三版精度均 pass（合法索引 + BF16 排名）。
- **PMU 解释**：P5 BF16 的 MTE2 1.92→4.00 µs、Fixpipe 1.43→3.76 µs、
  GM→L1 132→264 KB，均约翻倍；Cube 本身只占 10–11%，decode 是
  搬运/Fixpipe 主导。
- **判读**：PR33 融合单提交 + 16 位排序键把 P4/P5 压到 7–10 µs，但接口
  只返回索引、按 BF16 排名，与 p80 的 FP32 分数输出不同，成绩只作诊断。
  原接口最直接可兑现的是 prepared 绑定；是否采用取决于调用方能否复用输入。
- **不晋升**：本轮为诊断，当前最优仍为 `p80_live_qresident`。

## 计时（µs，p50，设备 4）

### 原接口（p59 脚本，20 次/样本）

| case | public | prepared | CANN | prepared vs public | CANN/prepared |
|---|---:|---:|---:|---:|---:|
| P4 | 18.07 | **15.32** | 16.48 | −15.2% | 1.076 |
| P5 | 17.86 | **14.33** | 16.34 | −19.8% | 1.140 |

### PR33 decode（10 次/样本，6 轮交错）

| case | fp8_native | fp8_tile256 | bf16_tile256 |
|---|---:|---:|---:|
| P4 | 7.12 | 7.11 | 7.10 |
| P5 | 7.85 | 7.50 | 9.61 |

- P4 三版相同，说明 batch=1 时是启动/固定开销主导。
- P5 BF16 相对 fp8_native +22.5%、相对 fp8_tile256 +28.2%。

## PMU（`main_kernel`）

| case | 变体 | task µs | blocks | Cube (占比) | Fixpipe (占比) | MTE2 (占比) | GM→L1 |
|---|---|---:|---:|---:|---:|---:|---:|
| P4 | fp8_native | 4.02 | 8 | 0.078 (4.6%) | 1.029 (61.1%) | 0.736 (43.7%) | 36 KB |
| P4 | bf16_tile256 | 4.66 | 8 | 0.155 (7.5%) | 1.405 (67.8%) | 0.978 (47.1%) | 72 KB |
| P5 | fp8_native | 7.61 | 28 | 0.310 (10.0%) | 1.433 (46.3%) | 1.919 (62.0%) | 132 KB |
| P5 | bf16_tile256 | 10.24 | 28 | 0.621 (11.2%) | 3.760 (67.8%) | 3.997 (72.1%) | 264 KB |

- decode 的 Cube 占比很低，Fixpipe/MTE2 是主项；BF16 使搬运与 Fixpipe
  翻倍，P5 因此慢约 35%（task duration）。

## 生成代码

| case | 变体 | SHA256 |
|---|---|---|
| P4 | fp8_native | `b26d5297…1010f7c` |
| P4 | fp8_tile256 | `e4f757ac…486b339` |
| P4 | bf16_tile256 | `5845605c…6e9f5615` |
| P5 | fp8_native | `d94ae2c5…b0bdcc9` |
| P5 | fp8_tile256 | `7c08f736…70becf5` |
| P5 | bf16_tile256 | `c64ba7ce…c5ba9d0` |

- BF16 的 N256×K128 单槽已占 64 KiB，dtype 配对两版都用单 K L0B 槽。
- P5 的非仿射缓冲版本告警保留在 `lower.log`。

## 当前最优

- 版本：`p80_live_qresident`
- 位置：`runs/p80-develop/sources/p80_live_qresident.py`
- 本轮未改算子，未晋升。

## 证据

- `raw/P4-public.log`、`raw/P5-public.log`：public/prepared/CANN 与正确性。
- `raw/P4/`、`raw/P5/`：`lower.log`、`paired.log`、三版 ASC、`asc.sha256`、
  `*-pmu.log` 与 `pmu-*` CSV。
- `sources/decode_*_one_l0b.py`：dtype 控制版源码。
