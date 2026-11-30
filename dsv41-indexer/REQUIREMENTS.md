# 需求

| ID | 需求 | 可观察完成条件 |
| --- | --- | --- |
| R1 | 语义：`o[b,m,n] = Σ_h relu(dot(q[b,m,h,:], k[b,n,:])) * w[b,m,h]`，b=1 | 与 torch 参考逐元素比较通过 |
| R2 | dtype：q/k bf16，w fp32，o fp32 | 输入输出 dtype 断言 |
| R3 | 固定维度：h=32，d=128；n 为 block_N 的整数倍；m 任意正整数 | 非法 shape 明确报错 |
| R4 | mask：位置 `j >= compress_lens[b,m]` 输出 `-inf`；decode 时 compress_lens 为标量 | 越界位置全为 -inf，合法位置有限 |
| R5 | fp4 fake-quant：host 端对 q/k 做 FP4(E2M1)+E8M0(每 32 元素) 量化反量化后再进 kernel | 与 V4.1 `fp4_act_quant(...,32,True)` 数值一致（同实现/同容限） |
| R6 | 范围外：top-k、candidate block、sort 留在 torch | 不在 kernel 内实现 |
| R7 | 精度：全部必选 case 与 torch 参考比较；容限在 establish-baseline 冻结 | 逐 case 报告 max_abs/相对误差 |
| R8 | 性能：以 torch 参考为分母，逐 case 记录 kernel 耗时；decode 与 prefill 分开 | 原始样本 + 统计 |
| R9 | 环境：162，tilelang main 562cbc7c，CANN 9.2.0，Ascend950PR | ENVIRONMENT.md 绑定 |
| R10 | 交付：`examples/indexer/indexer_fwd_v41.py` + 测试 + 复现说明 | 文件存在且可复现 |

## 必选 case（依据 V4.1 官方 config 扩展）

官方接口不是固定 shape：`h=32, d=128` 固定；`b` 默认 1（generate.py 覆盖为 1，ModelArgs 默认 4）；`m` 是 prefill 块或 decode 的 1；`n = end_pos // compress_ratio`，compress_ratio 取 1 或 2（layers 2-19 为 2，20-39 为 1），max_seq_len=64K。因此 n 最大 65536（ratio 1）或 32768（ratio 2）。

| 组 | case | b | m | n | 对应 |
| --- | --- | --- | --- | --- | --- |
| decode | dec-512 | 1 | 1 | 512 | 短上下文 |
| decode | dec-4k | 1 | 1 | 4096 | seq 4096 / ratio 1 |
| decode | dec-16k | 1 | 1 | 16384 | seq 32K / ratio 2 |
| decode | dec-32k | 1 | 1 | 32768 | seq 64K / ratio 2 |
| decode | dec-64k | 1 | 1 | 65536 | seq 64K / ratio 1 |
| prefill | pre-16-2k | 1 | 16 | 2048 | seq 4096 / ratio 2 |
| prefill | pre-16-4k | 1 | 16 | 4096 | seq 4096 / ratio 1 |
| prefill | pre-128-4k | 1 | 128 | 4096 | — |
| prefill | pre-128-8k | 1 | 128 | 8192 | — |
| prefill | pre-512-8k | 1 | 512 | 8192 | — |
| prefill | pre-512-16k | 1 | 512 | 16384 | seq 32K / ratio 2 |
| prefill | pre-1024-16k | 1 | 1024 | 16384 | — |
| diagnostic | pre-2048-32k | 1 | 2048 | 32768 | 长 prefill，按预算可选 |

所有 n 必须是 block_N 的整数倍（block_N 在 P2 固定，初值 64/128）。`m=2048,n=32768` 输出约 256MB fp32，只作诊断，不列为必需。

## 接口（目标）

```python
indexer_fwd_v41(q, k, weights, compress_lens) -> logits
# q: [m, 32, 128] bf16 (b=1)
# k: [n, 128] bf16
# weights: [m, 32] fp32
# compress_lens: [m] int32（decode 可传标量/长度 1）
# logits: [m, n] fp32，越界为 -inf
```

host 端顺序：fp4 fake-quant(q/k) → indexer_fwd_v41 → torch 侧 candidate/topk。
