# DeepSeek-V4.1 bf16 indexer on Ascend

- contract: operator-harness/project-contract@1
- project_id: dsv41-indexer
- revision: r1
- readiness: draft
- decision_sources: DECISIONS.md D1-D6（2026-11-25 用户确认）

## 目标与范围

在 `/home/w00933195/tilelang` 的 main 分支上，把 3.2 的 Ascend indexer kernel（来源 `tilelang-mlir-ascend/examples/indexer/indexer_fwd.py`）改造成 DeepSeek-V4.1 的 bf16 indexer：输入 q/k 为 bf16，host 端先做 fp4 fake-quant，kernel 输出 `sum_h relu(q·k) * w` 并对不可达位置写 `-inf`。

本期只做 `b=1` 的 index score kernel；top-k、candidate block 选择、sort 留在 torch，不在本算子范围。不做 FP4 Cube GEMM，不做训练/反向。

## 事实与计划入口

| 信息 | 唯一事实来源及使用方式 |
| --- | --- |
| 语义、case、容限、验收 | REQUIREMENTS.md R1-R10 |
| 阶段与依赖 | ROADMAP.md P0-P4 |
| 进展与候选 | STATE.md |
| 环境选择 | ENVIRONMENT.md（prepare-environment 后建立） |
| 预算与授权 | DECISIONS.md；RESOURCE_USAGE.md 未启用 |

## 仓库与集成约束

| 仓库 ID / 角色 | 目标仓库与集成目标 | 规范来源及确切版本 | 适用约束与未知项 |
| --- | --- | --- | --- |
| operator | `/home/w00933195/tilelang`，分支 `codex/dsv41-indexer/operator`，base `562cbc7c` | 仓库根 AGENTS.md、CONTRIBUTING.md、examples/ascend 现有写法；目标 main 562cbc7c | Ascend 后端 API：`tilelang.ascend.language`；1-D `T.Kernel`；`T.dual_copy`；`T.simd.vrelu/vmul`；不引入 AICPU |

实际 worktree 见 project.json repositories；新增文件计划放 `examples/indexer/`。

## 依赖与能力要求

| 依赖/能力 | 用途与实际要求 | 来源和验证入口 | 不满足时影响 |
| --- | --- | --- | --- |
| TileLang Ascend 后端 | bf16 `T.gemm`、`T.dual_copy`、`T.SimtVF/SimdVF`、`T.reduce_sum` | 162 venv 内 tilelang 0.1.15（main 562cbc7c）；最小 bf16 GEMM 探针 | 阻塞 port-baseline |
| torch_npu + CANN | 上板运行与计时 | `/home/w00933195/env.sh`，CANN 9.2.0 weekly | 阻塞上板 |
| Ascend950PR | 8 卡，dav-3510 | npu-smi；固定用卡 3 | 阻塞测量 |

## 早期检查计划

| 检查 ID | 对应规则 | 触发阶段 | 入口与 cwd | 成本/环境 | 通过条件与失败处理 |
| --- | --- | --- | --- | --- | --- |
| C1 | 仓库导入/API 可用 | 首次候选前 | `python -c "import tilelang.ascend.language"`，worktree 根 | CPU，秒级 | import 成功；失败回 prepare-environment |
| C2 | kernel lowering/编译 | 首次候选前 | `tilelang.compile(..., target="ascend")` | CPU，分钟级 | 编译成功；失败回 develop |
| C3 | 上板精度 | 每次候选 | run 内 pytest/脚本，卡 3 | NPU | 全部必选 case 通过；失败回 develop |
| C4 | 上板性能 | 每次候选 | 冻结计时脚本，卡 3 | NPU | 产出逐 case 样本；失败记 invalid |

## 交付条件与证据范围

| 交付项 ID | 内容与对应需求 | 必需/诊断 | 证据入口要求 | 缺失影响 |
| --- | --- | --- | --- | --- |
| D1 | `examples/indexer/indexer_fwd_v41.py` 源码 | required | worktree 文件 + CANDIDATE.md | 阻止交付 |
| D2 | 全部必选 case 精度 | required | run 内 validation 结果 | 阻止交付 |
| D3 | 逐 case 性能 vs torch | required | 原始样本 + 协议快照 | 阻止性能结论 |
| D4 | 复现说明 | required | DELIVERY.md | 阻止交付 |

交付形态：本地可用 + 可复现报告；不自动 commit/push/PR。

## 操作授权

| 动作 | 当前授权与来源 | 范围/条件 |
| --- | --- | --- |
| 本地开发、编译、测试 | 用户 2026-11-25 授权 | 仅项目 worktree 与 162 |
| commit / push / PR | not_authorized | 未授权 |
| merge / 部署 | not_authorized | 未授权 |

## 未决项与修订

| 问题 | 已有依据 | 阻塞范围 | 下一步 |
| --- | --- | --- | --- |
| 精度容限具体数值 | 3.2 示例用 rtol/atol 1e-3；4.1 为 bf16 | D2 | establish-baseline 固定 |
| block_Q/block_N 初值 | 3.2 npuir 版 16/64；main 版需重定 | P2 | port-baseline |
| `T.reduce_sum` 在 shared 上的行为 | 未验证 | P2 | port-baseline 探针 |

本次为首次建立（r1）。
