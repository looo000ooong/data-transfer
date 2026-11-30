# 节点任务

<!-- harness-metadata -->
- contract: operator-harness/node-task@4
- run_id: p1-prepare
- node: prepare-environment
- operation: bind-and-verify
- workspace_root: ../../../..
- project_id: dsv41-indexer
- project_dir: .workspace/dsv41-indexer
- owner: codeagent
- skill: .agents/skills/harness-prepare-environment/SKILL.md
- parent_run: not_applicable（首次任务）
- created_at: 2026-11-25T16:10:00+08:00
- performance_required: false
- diagnostics_required: false
- aicpu_policy: forbidden
<!-- /harness-metadata -->

## 目标与完成条件

绑定 162 上的执行环境（Python/venv、TileLang、torch/torch_npu、CANN），并用一个最小 bf16 Ascend kernel 验证“编译 + 上板 + 输出比较”链路。完成条件：环境身份可复现、探针通过、写出 ENVIRONMENT.md 与共享环境描述提案。
不包含：目标算子实现、性能测量、标杆建立。

## 输入与读取顺序

| 顺序 | 用途 | 路径 | snapshot/live | 身份/水位 | 必需性 |
| --- | --- | --- | --- | --- | --- |
| 1 | 项目契约 | .workspace/dsv41-indexer/PROJECT.md | snapshot | r1 | 必需 |
| 2 | 需求 | .workspace/dsv41-indexer/REQUIREMENTS.md | snapshot | r1 | 必需 |
| 3 | 决定 | .workspace/dsv41-indexer/DECISIONS.md | live | 起始 D1-D6 | 必需 |
| 4 | 源码 worktree | .workspace/dsv41-indexer/repos/operator | snapshot | 562cbc7c | 必需 |

## 执行方式

| 步骤 | 位置 | 入口 | 预期输出 | 失败动作 |
| --- | --- | --- | --- | --- |
| 1 | 162 host | `source /home/w00933195/env.sh` | CANN 9.2.0 激活 | 记录缺口 |
| 2 | 162 host | `/home/w00933195/tileops-venv/bin/python -c "import torch,torch_npu,tilelang"` | 版本与路径 | 记录缺口 |
| 3 | 162 host | 最小 bf16 GEMM 探针（卡 3） | 编译+运行+误差 | 回 prepare 修复 |
| 4 | 162 host | `npu-smi info` | 卡状态 | 记录 |

## 权限、预算与归属

- 环境绑定：162 / Ascend950PR / 卡 3
- 授权来源：DECISIONS D1-D6；用户 2026-11-25 授权本地开发与上板
- 预算：本节点 1 次编译 + 1 次运行（分钟级）
- 可修改文件：`.workspace/dsv41-indexer/**`
- 工作空间：项目 worktree，独立 TILELANG_CACHE_DIR
