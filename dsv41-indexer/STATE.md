# 状态

- 当前阶段：p37-develop 完成——topk 搬运收窄 / score 重叠 / 通用接口边界
- 当前交付：`delivery/indexer_fwd_v41.py`（p37 = p36 + C1 + C3）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 性能概况（P1–P8，ours/baseline ratio）：P1 0.70、P2 0.74、P3 0.63、P4 0.63、P5 0.64、
  P6 0.22（单次噪声，常态 ~0.85）、P7 0.87、P8 0.80
- 本轮结论：
  1. A（topk 只 copy `ceil(cl/64)*64`）：组件 −13.1%/−13.3%，端到端不变。
  2. B（score 先发两组 GEMM 再 drain）：组件 P2 −28.6%、P3 −2.8%，端到端不变。
  3. **全流程临界路径是 AIV 向量工作量**（score epilogue + topk 扫描），不是 Cube/Fixpipe/MTE2；
     A/B 的收益被跨 kernel 重叠吸收。
  4. C1（apply_mask=False 用逻辑宽度 C）与 C3（非单调 lengths 用组最大值）已修并进交付。
  5. C2（负分数）受 bisheng `Unsupported scalar instruction in AIV loop` 限制，未落地。
- 下一步：降 AIV 向量工作量；C2 需绕开后端限制。
