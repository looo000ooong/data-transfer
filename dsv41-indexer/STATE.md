# 状态

- 当前阶段：p33-develop（harness）完成——P1–P8 从 0.37–0.77x 提升到 0.49–0.87x
- 当前交付：`delivery/indexer_fwd_v41.py`（sha256 `3ff5ed47…`）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 性能概况（P1–P8，ours/baseline ratio）：P1 0.62、P2 0.56、P3 0.49、P4 0.77、P5 0.74、P6 0.82、P7 0.87、P8 0.83
- 本轮改动：修复无效槽填尾的 masked-vsts 确定性 bug；mask 融进 topk（n<=32768）；topk 只扫可见 chunk；mask kernel 56 blocks
- 当前瓶颈：P2/P3 的 score（249.6/525.1µs，地板 182/363）与 topk（134.7/264.1µs）；decode 已接近 baseline
- 在途作业：none
- 下一步候选：P1 小 n topk 固定开销；P2/P3 score 结构优化；topk 与 score 融合（历史证明难）
