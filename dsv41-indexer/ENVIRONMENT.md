# 项目环境绑定与使用约定

- contract: operator-harness/environment-index@2
- project_id: dsv41-indexer
- revision: r1
- accepted_from: runs/p1-prepare/RESULT.md

## 执行阶段绑定

| 阶段 | 环境类别/ID | 描述路径、修订与摘要 | 所需能力/证据 | 缺口 |
| --- | --- | --- | --- | --- |
| development | onboard/ubuntu162-ascend950pr | .workspace/environments/onboard/ubuntu162-ascend950pr/revisions/r1.md | tilelang main + torch_npu import、bf16 GEMM 编译 | none |
| device | onboard/ubuntu162-ascend950pr | 同上 | 卡 3 上板运行与输出比较 | none |
| simulation | deferred | — | 不适用 | 后续设计 |

## 项目专属路径与依赖

- 源码 worktree：`.workspace/dsv41-indexer/repos/operator`（base 562cbc7c）
- 构建/缓存：`runs/<run>/cache`（TILELANG_CACHE_DIR 按 run 隔离）
- 共享 Python/TileLang/CANN：复用，无项目覆盖

## 本项目使用约定

| 动作 | 授权来源 | 范围/限制 |
| --- | --- | --- |
| 编译/JIT | DECISIONS D1-D6 | 项目 worktree + run cache |
| 设备运行/计时 | 用户 2026-11-25 | 卡 3，单次超时 600s |
| 诊断采集 | P3 按需 | 不默认开启 |

## 未决问题与修订影响

- 精度容限与计时协议在 P1 固定。
- 首次建立 r1。
