# p74 复编原算子，核对缓冲布局并复测

本轮用 p71 晋升的 `p70_p2_n256_stage3` 原源码。p73 的 P3 为 419.59 µs，CANN 为 398.77 µs。WSL 干净构建生成的 P3 使用 `% 3` 选 K L1 槽，L0C 和 C→V UB 按 tile 轮转。p71 工作机 ASC 则使用 `& 1` 和固定的 C→V 地址。

## 工作机准备

在独立 checkout 和空构建目录中编译 TileLang。沿用工作机 Ascend 950 的构建流程，启用 Ascend 后端，并让运行脚本使用这个新构建的 Python 包和动态库。保留 CMake 配置和编译日志。

```bash
git fetch https://github.com/tile-ai/tilelang.git f31c019d7791c4d5c353ae34cc908ab1a7d7835c
git switch --detach f31c019d7791c4d5c353ae34cc908ab1a7d7835c
git submodule update --init --recursive
```

## 执行

固定同一卡，使用工作机现有的 CANN 9.2 对照和新 TileLang 构建。在 `data-transfer` 根目录运行：

```bash
OUT=$(mktemp -d /tmp/indexer-p74.XXXXXX)
bash dsv41-indexer/todo/p74/run.sh "$OUT"
```

脚本记录 TileLang 导入路径、提交、实际加载的编译库哈希、算子源码哈希和设备配置，生成 P2/P3 ASC，并在同一计时环中交错测 TileLang 与 CANN。P3 跑两轮，每轮保留六组原始样本及 p50/p90。另跑 P2/P3 边界和 P1–P8 的正式入口与独立参考精度。失败时回传已生成的文件和失败日志。

对照仓库 `runs/p71-develop/raw/merged-P3.asc` 核对 K L1 的索引、L0C/UB 轮转以及两个 AIV 的分支。若工作机仍生成 `& 1`，保留完整配置、两份 ASC 和 lowering 日志，先排查实际加载的编译库及配置。复测成绩按对应的工作机 ASC 解读。

若精度全过且两个 P3 复测呈现稳定差异，在同一卡追加一组轻量汇总：

```bash
bash dsv41-indexer/todo/p72/collect.sh "$OUT/pmu" P3 cann-P3
```

回传 `$OUT`、构建配置及日志。工作机只采普通计时、精度、ASC 和上述汇总计数。
