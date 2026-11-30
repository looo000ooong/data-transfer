# 候选 C3（未采纳）

- parent: C2
- source: runs/p6-develop/variant_c3.py
- 改动：block_Q=16 个 query 共享一个 K tile；acc (block_Q*H, blk_n)
- 结果：精度通过；性能与 C2 持平（prefill 无改善）
- 结论：不采纳，恢复 C2
