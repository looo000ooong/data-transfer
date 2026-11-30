# BASELINE（p1-baseline）

- contract: operator-harness/baseline@2
- project_id: dsv41-indexer
- run_id: p1-baseline
- readiness: ready
- performance_kind: measured
- environment: ubuntu162-ascend950pr r1，卡 3
- created_at: 2026-11-25T16:35:00+08:00

## 比较语义

正确性参考与性能分母均为 V4.1 `inference/model.py` 的 `Indexer.forward` 语义：
`o[m,n] = Σ_h relu(dot(q[m,h,:], k[n,:])) * w[m,h]`，`j >= compress_lens` 置 `-inf`。
q/k 先做 FP4(E2M1)+E8M0(每 32 元素) fake-quant（对应 `fp4_act_quant(...,32,True)`）。

## 参考实现

- 文件：`runs/p1-baseline/reference.py`
- `fp4_fake_quant`：按 32 元素分组，`scale=2^ceil(log2(amax/6))`，clamp 到 ±6 后取最近 E2M1 档位，再乘回 scale。
- `ref_score`：按 m 分块（元素预算 32M）做 fp32 einsum → relu → 加权求和 → mask。
- 已知差异：torch 版档位取整用 argmin，硬件 FP4 cast 的舍入模式可能不同；对 top-k 影响待 P2 验证。

## 计时协议

- 设备：卡 3，`torch.npu.synchronize()` 前后 wall time。
- 预热 5 次，重复 20 次，取中位数；同一组输入同时用于两个实现。
- 两个口径：
  - `full`：fake-quant(q/k) + score + mask，代表 V4.1 host 路径。
  - `score_only`：只算 score + mask，作为 kernel 的直接分母。
- 注意：torch 的 fake-quant 是朴素实现（逐元素 8 档 argmin），远慢于 TileLang `fp4_quant_kernel`，所以 `full` 对小 case 不具代表性。

## 逐 case 结果（µs，中位数）

| case | m | n | full | score_only | quant |
| --- | --- | --- | --- | --- | --- |
| dec-512 | 1 | 512 | 470.8 | 173.0 | 306.6 |
| dec-4k | 1 | 4096 | 542.0 | 177.8 | 387.9 |
| dec-16k | 1 | 16384 | 968.7 | 171.5 | 785.4 |
| dec-32k | 1 | 32768 | 1580.3 | 191.7 | 1412.8 |
| dec-64k | 1 | 65536 | 2820.1 | 205.9 | 2628.3 |
| pre-16-2k | 16 | 2048 | 441.2 | 127.9 | 326.3 |
| pre-16-4k | 16 | 4096 | 493.8 | 134.9 | 387.5 |
| pre-128-4k | 128 | 4096 | 884.5 | 466.8 | 447.6 |
| pre-128-8k | 128 | 8192 | 1562.8 | 962.8 | 572.0 |
| pre-512-8k | 512 | 8192 | 4548.6 | 3556.6 | 992.7 |
| pre-512-16k | 512 | 16384 | 8408.3 | 7180.2 | 1255.3 |
| pre-1024-16k | 1024 | 16384 | 16263.6 | 14391.8 | 1914.6 |

原始样本：`bench2.log`；脚本：`bench_torch2.py`。

## 选择与使用规则

- kernel 性能验收用 `score_only` 作为分母；`full` 仅作端到端背景。
- 若 P2 把 fake-quant 也放进 kernel 路径，则用 `full` 重新比较，不能混用。
- 容限：`rtol=1e-2, atol=1e-2`，并报告 `max_abs / ref_absmax`。
- 复查条件：参考语义、case、dtype、设备或计时协议变化时重建。

## 来源覆盖

| 来源 | 用途 | 结论 |
| --- | --- | --- |
| HF `deepseek-ai/DeepSeek-V4.1-Flash-1017` inference/model.py | 语义与接口 | 采用 |
| 同仓 inference/kernel.py `fp4_act_quant` | fake-quant 语义 | 采用 |
| `tilelang-mlir-ascend/examples/indexer/indexer_fwd.py` | 3.2 Ascend 实现 | 移植参考，不作性能分母 |
| `tilelang` main `examples/deepseek_v32/fp8_lighting_indexer.py` | CUDA 3.2 | 仅语义参考 |
