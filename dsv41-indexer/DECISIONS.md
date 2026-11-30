# 决定

| ID | 日期 | 问题 | 回答/决定 | 作用域 |
| --- | --- | --- | --- | --- |
| D1 | 2026-11-25 | 基线文件与落地仓 | 基线用 `tilelang-mlir-ascend/examples/indexer/indexer_fwd.py`（3.2 npuir）；落地在 `/home/w00933195/tilelang` main | 全项目 |
| D2 | 2026-11-25 | batch | 先只支持 b=1 | P2 |
| D3 | 2026-11-25 | mask 接口 | kernel 收 `compress_lens`，内部对 `j >= compress_lens` 写 -inf | P2 |
| D4 | 2026-11-25 | fp4 fake-quant | host 端先 fake-quant，再进 bf16 kernel（方案 B） | P2 |
| D5 | 2026-11-25 | 性能分母 | torch 参考 | P1 |
| D6 | 2026-11-25 | 分支 | 允许直接切分支；实际用 projectctl 建 worktree（codex/dsv41-indexer/operator，base 562cbc7c） | P0 |
| D7 | 2026-11-25 | case 矩阵 | 按 V4.1 官方 config 扩展：decode n 到 64K，prefill 覆盖 ratio 1/2；h=32,d=128 固定，b=1 | P1 |
