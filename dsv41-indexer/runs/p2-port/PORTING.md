# 移植说明

- contract: operator-harness/porting@1
- project_id: dsv41-indexer
- run_id: p2-port
- reference: tilelang-mlir-ascend/examples/indexer/indexer_fwd.py（3.2，npuir）
- aicpu_status: not_used

## 逐项对应

| 参考（3.2 npuir） | 本候选（V4.1 main Ascend） | 说明 |
| --- | --- | --- |
| fp16 q/k | bf16 q/k | R2 |
| 单序列 `total_q=seq*heads` | `q[m,32,128]`，b=1 | D2 |
| `Weights[total_q,1]` | `w[m,32]` | 4.1 每 head 权重 |
| `ks/ke` | `compress_lens[m]` | D3 |
| `T.Kernel(num_q_blocks, is_npu=True)` | `T.Kernel(32)` + `T.Persistent` | main 只支持 1-D grid；避免 131k block 崩溃 |
| `T.gemm(q_shared,k_shared,acc_s,b_transpose=True)` | `T.gemm(k_l1,q_l1,acc_l0c,transpose_B=True)` | A/B 顺序 + L1/L0 |
| `T.copy(acc_s, acc_ub)` | `T.dual_copy(acc_l0c, logits_ub)` | main 的 L0C→UB 必须 dual_copy |
| `T.vrelu`/`T.vmul` | `T.max(...,0)` + `*w` in `T.SimtVF` | main 的向量算子为 `T.simd.*`；此处用 SIMT 逐行归约更直接 |
| `T.reduce_sum` on shared slice | `T.serial(h)` 累加 | 避免 shared 跨行归约的不确定性 |
| `-inf` 内联 | 独立 `_mask_kernel` | dual_copy 不暴露 AIV 行偏移 |
| 无 | host 端 fp4 fake-quant（调用方） | D4 |

## 语义保持

- 输出 `[m,n]` fp32，`j >= compress_lens[i]` 为 `-inf`。
- top-k / candidate block / sort 不在本候选内。
- 未引入 AICPU 或 host 回退。
