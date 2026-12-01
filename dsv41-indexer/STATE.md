# 状态

- 当前阶段：p34-develop 完成——topk 平凡快路径，P1 0.62→0.80
- 当前交付：`delivery/indexer_fwd_v41.py`（p35）
- baseline 口径：`/home/w00933195/test.md` 的 P1–P8；ops-transformer 9.2.0 源码构建（li920，amortized）
- 性能概况（P1–P8，ours/baseline ratio）：P1 0.80、P2 0.56、P3 0.48、P4 0.91、P5 0.79、P6 0.73、P7 0.82、P8 0.74
- 本轮改动：topk 平凡快路径（n<=1024 且 cl<=K 直接输出 0..cl-1）；分支只对小 n 编译，避免拖慢 P2/P3
- 当前瓶颈：P2/P3 的 score（249.6/525.1µs）与 topk（~135/~270µs）；decode 已接近 baseline
- 下一步：见 `TODO.md`（topk 行间流水、score 结构、融合）
