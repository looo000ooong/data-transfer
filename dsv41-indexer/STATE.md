# 状态

- 当前阶段：p16-analysis 完成——真瓶颈=fixpipe 405µs(85%)，非cube；radix指令数更多不划算；唯一路径=融合+三pipe重叠
- 当前候选：C7（runs/p12-develop）
- 最佳已验证候选：C8（C7 + score T.Pipelined num_stages=4；pre-1024-16k 端到端 883 µs）
- 性能概况（vs CANN lightning_indexer，C7 端到端）：
  - decode：0.71-1.22x（dec-512 0.98x、dec-4k 1.22x）
  - prefill m<=128：0.79-1.55x
  - prefill m>=512：0.56-0.68x（差距来自未融合）
- topk 单算子：比 torch.topk 快 ~1.5x（pre-1024-16k 端到端 1069.8 → 916.4 µs）
- 已证伪：q 重载、gemm 单独瓶颈、block_Q/K 复用（旧 epilogue）、T.Pipelined 自动多缓冲、blk_n=256 L0B 常驻、topk 融进当前 N-split score kernel、bf16 logits 做 topk
- 已定位并修复：epilogue SIMT VF、mask 空转、grid 2 波不均衡、AIC/AIV 无重叠、topk 5 个 SIMD 坑
- 当前瓶颈：与 CANN 的差距是融合差距（CANN 单 kernel score+topk；我们两 kernel + logits 往返 GM）
- 在途作业：none
- 下一步：完整重写为单 kernel 三pipe重叠（cube/fixpipe/topk），目标墙钟逼近 fixpipe 地板 ~405µs；属大工程

## 阻塞

none
