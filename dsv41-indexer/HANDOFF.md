# DeepSeek-V4.1 Indexer 调优交接说明

面向“换一台新设备继续调优”的场景。先读第 0 节，再按第 7 节的最小清单把环境跑通。

## 0. 当前结论（一句话）

- 当前最优实现是 **PR #34**（tilelang 分支 `84c4bab5`），已 vendored 到
  `dsv41-indexer/delivery/pr34_indexer/`，入口 `delivery/indexer_topk.py`。
- 性能指标采用 **kernel-only**：`do_bench(..., backend="msprof")`，只计设备内核时间。
- 八例 kernel-only 相对 CANN：P1 1.29×、P2 1.19×、P3 1.16×、P4 1.59×、
  P5 1.20×；P6–P8 是 0.89–0.90×（CANN 领先）。
- 公开入口端到端 P6–P8 约 26 µs（score、select 两次提交），旧 p90 单提交约
  18.9 µs；端到端口径只作参考，不作为本轮指标。

## 1. 机器与目录

服务器 162（`root@141.61.15.162`），Ascend950PR，28 AIC / 56 AIV，UB 248 KiB，
L1 512 KiB，L0C 256 KiB。本机 SKU 为 **9579**：128 GiB HBM，对应 1.6 TB/s；
112 GiB 的 957b/957bx 才是 1.4 TB/s。

| 用途 | 路径 |
|---|---|
| 稳定 TileLang 树（交付用） | `/home/w00933195/tilelang`，commit `f31c019d` |
| PR #34 TileLang 树 | `/home/w00933195/pr34repo`，commit `84c4bab5` |
| PR #34 内核包 | `pr34repo/examples/ascend/lightning_indexer/{indexer.py,_kernels.py,__init__.py}` |
| PR #34 计时脚本 | `/home/w00933195/p39-sim/bench_pr34.py`、`repro_pr34_big.py` |
| CANN 9.2 | `/home/CANN/9.2.0.weekly.20260909/cann-9.2.0` |
| CANN 9.3 | `/home/CANN/9.3.0.weekly.20260930/cann-9.3.0` |
| 9.2 环境脚本 | `/home/w00933195/env.sh` |
| Python 3.12 venv | `/home/w00933195/tileops-venv` |
| CANN LightningIndexerV2 封装 | `/home/w00933195/li920_py` |
| data-transfer 克隆 | `/home/w00933195/dt_push2` |
| harness 工作区 | `/home/w00933195/harness-ws` |
| harness 项目镜像 | `/home/w00933195/harness-ws/.workspace/dsv41-indexer` |
| roofline skill | `/home/w00933195/harness-ws/.agents/skills/ascend-roofline` |

设备选择：`npu-smi info` 先确认目标卡 `Health=OK`、`NPU Util=0`、无 python 进程。
0 号卡长期有进程；5/6/7 曾空闲。不要用 `Alarm` 或正在跑任务的卡。

## 2. TileLang 仓与 PR #34 用法

### 2.1 两棵树的分工

- `/home/w00933195/tilelang`：稳定树，`f31c019d`，data-transfer 交付入口用它。
- `/home/w00933195/pr34repo`：PR #34 分支，`84c4bab5`，包含当前最快的内核
  （长 decode 8.8–9.0 µs）。PR #34 的 kernel 也已在 9.2 + `f31c019d` 下验证可编译。

`PYTHONPATH` 决定加载哪棵树；日志会打印
`Loading tilelang libs from dev root: <path>/build`。在仓库根目录直接 `import tilelang`
会优先加载仓库里的 `build/lib`，不是 site-packages。

### 2.2 PR #34 包结构

```
examples/ascend/lightning_indexer/
  __init__.py      # 导出 indexer_fwd_v41_topk / _batched / prepare_short_decode
  indexer.py       # host 入口与 shape 分派
  _kernels.py      # AscendC kernels（score / topk / prefill / short decode）
```

公开入口：

```python
from lightning_indexer import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched

indices, values = indexer_fwd_v41_topk(q, k, weights, lengths, topk=512)
indices, values = indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512)
```

单 batch 输入：BF16 Q `[S,32,128]`、BF16 K `[C,128]`、FP32 W `[S,32]`、
int32 lengths `[S]`。多 batch 在各输入前加 batch 维。Q/K 的 FP4 fake-quant 由
调用方先做。输出为 int32 升序索引 + FP32 分数，不足 topk 填 `-1/-inf`。

### 2.3 用哪套环境

CANN 9.2（data-transfer 交付、PR34 已验证）：

```bash
source /home/w00933195/env.sh
export PATH=$PATH:/root/miniconda3/bin
export PYTHONPATH=/home/w00933195/tilelang      # 或 /home/w00933195/pr34repo
export ASCEND_RT_VISIBLE_DEVICES=4
export TILELANG_CACHE_DIR=/tmp/pr34-cache-<tag>
```

CANN 9.3（对方工作流；重建 tilelang 时新代码需要
`--cce-disable-device-cvlink-mmap`，9.2 的 bisheng 不认）：

```bash
source /home/CANN/9.3.0.weekly.20260930/cann-9.3.0/set_env.sh
export CXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11
export PATH=/root/miniconda3/envs/wyl/bin:/root/miniconda3/envs/ascendc/bin:\
/home/CANN/9.3.0.weekly.20260930/cann-9.3.0/x86_64-linux/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=4
export PYTHONPATH=/home/w00933195/pr34repo
export TILELANG_CACHE_DIR=/home/w00933195/.tilelang-cache-pr34fix3
```

注意：`TILELANG_CACHE_DIR` 每个配置单独用。缓存命中会让“改过的 kernel”看起来
1 秒就通过，掩盖回归；验证改动时务必换新目录。

## 3. Baseline 怎么构建

Baseline 是 CANN `LightningIndexerV2`，通过 `li920_py` 的
`cann_ops_transformer` 调 torch_npu 算子。核心代码在
`/home/w00933195/p39-sim/bench_pr34.py`：

```python
import cann_ops_transformer as c

md = c.lightning_indexer_metadata(
    32, 1, 128, K,
    batch_size=B, max_seqlen_q=S, max_seqlen_k=C,
    layout_q="BSND", layout_k="BSND",
    mask_mode=3 if S > 1 else 0,
    cmp_ratio=r if S > 1 else 1,
)
bfn = lambda: c.lightning_indexer(
    q, k, w, K, metadata=md, max_seqlen_q=S,
    layout_q="BSND", layout_k="BSND",
    mask_mode=3 if S > 1 else 0,
    cmp_ratio=r if S > 1 else 1,
    return_value=1,
)
```

- CANN 的 K 形状是 `[B, C, 1, D]`；我们自己的入口是 `[C, D]` / `[B, C, D]`。
- `mask_mode=3` 用于 prefill（S>1），decode（S=1）用 0；`cmp_ratio=r` 同理。
- 输入先做 FP4 fake-quant：`q = fp4_fake_quant(q)`、`k = fp4_fake_quant(k[:, :, 0, :])`。
- 物理 key 数按 `C = L // r`，不是原始 L。P6 的 `L=65536, r=2`，物理 C=32768。

### 3.1 P1–P8 形状

| case | B | S | L | r | 物理 C | topk |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 1 | 512 | 512 | 2 | 256 | 256 |
| P2 | 1 | 4096 | 4096 | 2 | 2048 | 512 |
| P3 | 4 | 2048 | 2048 | 1 | 2048 | 512 |
| P4 | 1 | 1 | 2048 | 1 | 2048 | 512 |
| P5 | 16 | 1 | 4096 | 2 | 2048 | 512 |
| P6 | 1 | 1 | 65536 | 2 | 32768 | 512 |
| P7 | 1 | 1 | 32768 | 1 | 32768 | 512 |
| P8 | 1 | 1 | 32768 | 1 | 32768 | 512 |

可见长度：prefill 第 s 行 `cl_s = (s+1)//r`；decode `cl_s = C`。

## 4. 性能怎么测（内核口径）

### 4.1 主口径：do_bench msprof

ours 和 CANN 用**同一个** `do_bench(..., backend="msprof")`，只统计设备内核时间，
不含 Python 分配/视图/launch 提交：

```python
from tilelang.profiler import do_bench

fn = lambda: indexer_fwd_v41_topk(q[0], k[0], w[0], ln[0], topk=K)
fn(); torch.npu.synchronize()
t_ours = do_bench(fn, backend="msprof", warmup=25, rep=100,
                  early_stop_baseline=None) * 1000   # ms -> µs

bfn(); torch.npu.synchronize()
t_cann = do_bench(bfn, backend="msprof", warmup=25, rep=100,
                  early_stop_baseline=None) * 1000
```

- `do_bench` 自己做 warmup、自动决定 repeat，并过滤它插入的 cache-flush kernel。
- 每次调用重新分配输出，和真实调用一致。
- **重要限制**：`do_bench(backend="msprof")` 的解析器按 kernel 名聚合；同名多 kernel
  且分属 AIC/AIV 时只取 AIC 记录（`dur_list = aic_list or aiv_list`）。PR #34 的
  score/select 都叫 `main`，select 是 AIV-only，会被丢掉，导致 P6–P8 从 20.24 µs
  被低估成 8.8–9.0 µs。多 kernel 场景用 `msprof op` 的 `OpBasicInfo.csv` 复核。
- 一行一个 case 输出：`case B S C K acc ours_us cann_us cann/ours`。

运行：

```bash
cd /home/w00933195/p39-sim
/home/w00933195/tileops-venv/bin/python bench_pr34.py /home/w00933195/pr34repo P6
# 或 P2,P3
```

### 4.2 端到端口径（只作参考）

p97 用的是 `perf_counter` 包住完整公开调用：

```python
start = time.perf_counter()
for _ in range(inner):           # inner=20
    fn()
torch.npu.synchronize()
us = (time.perf_counter() - start) * 1e6 / inner
```

这个口径会包含 Python/launch 开销。PR #34 的 P6–P8 内核 8.8 µs，但公开调用约
26 µs；旧 p90 单提交公开约 18.9 µs。两者不能混着比较。

### 4.3 单 kernel PMU / timeline

```bash
msprof op --aic-metrics=Memory,PipeUtilization \
  --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel \
  python <your_bench.py>
```

解析 `OpBasicInfo.csv`、`PipeUtilization.csv`、`Memory.csv`。kernel 名通常是 `main`；
非 `main` 的 prim_func 需要单独指定。模拟器入口是
`msprof op simulator --soc-version=Ascend950PR_9589`，不是靠 `LD_LIBRARY_PATH`。

### 4.4 当前 kernel-only 结果（CANN 9.2，卡 4）

| case | ours µs | CANN µs | CANN÷ours | MFU | BWU |
|---|---:|---:|---:|---:|---:|
| P1 | 15.1 | 19.5 | 1.291 | 9.41% | 22.25% |
| P2 | 204.9 | 242.9 | 1.185 | 44.36% | 15.68% |
| P3 | 359.3 | 417.6 | 1.162 | 50.62% | 18.06% |
| P4 | 7.0 | 11.1 | 1.588 | 0.63% | 4.94% |
| P5 | 12.0 | 14.4 | 1.200 | 5.92% | 46.09% |
| P6 | 20.24 | 18.1 | 0.894 | 3.51% | 26.75% |
| P7 | 20.24 | 18.1 | 0.894 | 3.51% | 26.75% |
| P8 | 20.24 | 18.2 | 0.899 | 3.51% | 26.75% |

## 5. Harness 的构建与使用

Harness 是 `tilelang-mlir-ascend` 的 `harness` 分支，skill 驱动，不是 CLI。
本机工作区 `/home/w00933195/harness-ws`，项目镜像
`.workspace/dsv41-indexer`。

### 5.1 安装/建项目

```bash
# 安装 skills 到工作区（会写 .agents/skills 和 AGENTS.md 块）
python3 <harness>/scripts/install_codex_skills.py --workspace /home/w00933195/harness-ws

# 新建项目
python3 .agents/skills/harness-new-project/scripts/projectctl.py \
  --workspace . --project dsv41-indexer --owner <session> create --title "DeepSeek V4.1 indexer"

# 加仓库 worktree
python3 .agents/skills/harness-new-project/scripts/projectctl.py \
  --workspace . --project dsv41-indexer --owner <session> add-repo \
  --name operator --source <repo> --revision <commit-ish>
```

162 的系统 `python3` 是 3.8，`projectctl.py` 用了 `Path.is_relative_to`，会失败；
用 `/home/w00933195/tileops-venv/bin/python`（3.12）。

### 5.2 五个节点与记录

`prepare-environment → establish-baseline → port-baseline → analysis → develop`。
每个 run 目录 `.workspace/<id>/runs/<run-id>/` 有 `TASK.md` + `RESULT.md`；
port-baseline 还要 `CANDIDATE.md`、`PORTING.md`、`PRECHECK.md`、`ANALYSIS_DATA`；
交付加 `DELIVERY.md`。项目级记录：`project.json`、`PROJECT.md`、`REQUIREMENTS.md`、
`ROADMAP.md`、`STATE.md`、`EXPERIMENTS.md`、`DECISIONS.md`、`ENVIRONMENT.md`、
`BASELINE.md`。

实际 dsv41-indexer 只用了 `projectctl.py`、SKILL.md 节点契约和模板；`evaluate.py`、
`runctl.py`、`searchctl.py` 没走，RESULT 是手写的。如果要机器可校验的证据，
新设备上可以补用 `evaluate.py`。

### 5.3 Roofline / MFU / BWU

skill 路径：`/home/w00933195/harness-ws/.agents/skills/ascend-roofline/`。

```bash
cd .../ascend-roofline/scripts
python calculate_mfu.py --engine cube --device 950pr --device-cores 28 --cores 28 \
  --dtype bf16 --useful-ops <N> --time <T> --unit us --json

python calculate_bwu.py --csv <bytes.csv> --row <n> --column bytes --amount-unit B \
  --resource HBM --direction read+write --time-us <T> --time-scope task \
  --time-source "do_bench msprof kernel-only" --peak-gbps 1600 \
  --peak-source "950PR 9579 HBM 1.6 TB/s"
```

峰值：Cube bf16 378 TFLOPS、Vector fp32 23 TFLOPS、HBM 1.6 TB/s（9579）。
平衡点 236 FLOP/B。

公式：

```
F_useful = 2·B·H·D·Σ_s cl_s
MFU% = (F_useful / t) / 378e12 × 100

D_bytes = Q + K + W + L + O + 中间张量
BWU% = (D_bytes / t) / 1.6e12 × 100

AI = F_useful / D_bytes
T_floor = max(F_useful/378e12, D_bytes/1.6e12)
```

长 decode 的 `D_bytes` 要加 logits 写+读 `2·B·C·4`；短 decode 加 scratch
`2·B·C·4`；prefill 融合核不加。topk 是 Vector 工作，不计入 Cube MFU。

## 6. data-transfer 仓是以前的工作，怎么参考

克隆在 `/home/w00933195/dt_push2`，远端
`https://github.com/looo000ooong/data-transfer.git`，分支 `main`。项目根是
`dsv41-indexer/`。

### 6.1 目录

```
dsv41-indexer/
  delivery/indexer_topk.py          # 当前交付入口（PR #34）
  delivery/pr34_indexer/            # vendored PR #34 包
  todo/pNN/                         # 用户下发的每轮任务，只读，不要改
  runs/pNN-develop/                 # 每轮证据
    RESULT.md / summary.json
    sources/                        # 候选源码
    raw/                            # 日志、ASC、哈希、失败日志
  ROUND_pNN.md                      # 每轮报告
  STATE.md                          # 当前最优与轮次状态
  EXPERIMENTS.md                    # E01... 实验记录
  DELIVERY.md                       # 交付说明、指标、MFU/BWU
```

### 6.2 怎么用

- **先读 `DELIVERY.md`**：当前最优、接口、kernel-only 指标、MFU/BWU、历史口径。
- **再看 `STATE.md` 和 `EXPERIMENTS.md`**：p50–p97 的演进、每轮为什么晋升/不晋升。
- **需要原始证据时进 `runs/pNN-develop/`**：`RESULT.md` 是结论，`raw/` 是日志和
  ASC 哈希，`sources/` 是当轮候选。
- **`todo/pNN/` 只读**：那是用户给下一轮的指导，不要修改；新设备上如果要新任务，
  按同样的目录约定新建，不要覆盖历史。
- 历史最优：P3 用 `p90_radix7`、P5 `p83`、P4 `p82`、其余 `p80`；这些已被
  PR #34 取代。p96 是 p90 线里长 decode 最强的候选（预绑定 13.0–13.3 µs），
  可作对照，但不要拿它的公开入口当基准。

### 6.3 提交与同步约定

```bash
cd /home/w00933195/dt_push2
source /home/l00937238/set_proxy.sh;   # 注意用分号，脚本会 exit 5
git add <具体文件>
git commit -m "..."
git push origin main
```

- 网关对单次 push 有大小限制（约 80 KB 较稳），大文件/多 ASC 要拆成多个小提交。
- 每轮完成后把 `ROUND_pNN.md`、`STATE.md`、`EXPERIMENTS.md`、`DELIVERY.md` 和
  `runs/pNN-develop/` 镜像到
  `/home/w00933195/harness-ws/.workspace/dsv41-indexer/`。
- `todo/pNN/` 永远不提交修改。

## 7. 新设备最小起步清单

```bash
# 1) 看卡
npu-smi info

# 2) 环境（9.2 + 稳定树）
source /home/w00933195/env.sh
export PATH=$PATH:/root/miniconda3/bin
export PYTHONPATH=/home/w00933195/tilelang
export ASCEND_RT_VISIBLE_DEVICES=<idle-id>
export TILELANG_CACHE_DIR=/tmp/dsv41-$(date +%s)

# 3) 跑 PR #34 kernel-only 单例
cd /home/w00933195/p39-sim
/home/w00933195/tileops-venv/bin/python bench_pr34.py /home/w00933195/pr34repo P6

# 4) 跑全量
/home/w00933195/tileops-venv/bin/python bench_pr34.py /home/w00933195/pr34repo \
  P1,P2,P3,P4,P5,P6,P7,P8

# 5) 算 MFU/BWU
cd /home/w00933195/harness-ws/.agents/skills/ascend-roofline/scripts
/home/w00933195/tileops-venv/bin/python calculate_mfu.py --engine cube \
  --device 950pr --device-cores 28 --cores 28 --dtype bf16 \
  --useful-ops 268435456 --time 8.8 --unit us --json
```

### 常见坑

- **PYTHONPATH 决定 tilelang 树**：交付用 `/home/w00933195/tilelang`，PR #34 用
  `/home/w00933195/pr34repo`；日志里的 `Loading tilelang libs from dev root` 要核对。
- **缓存**：每个配置换新的 `TILELANG_CACHE_DIR`，否则缓存命中会掩盖改动。
- **设备**：不要用 `Alarm` 或忙卡；CANN baseline 对热状态敏感，冷/热可差约 9%。
  同轮 ours/CANN 要交替、反序各跑一轮。
- **507035**：`fp4_fake_quant` 在计时区外可能间歇报 `device error type 3,
  error code 507035`；保留失败日志，换健康卡整轮重跑。
- **python**：系统 `python3` 是 3.8，用 `/home/w00933195/tileops-venv/bin/python`。
- **代理**：`source /home/l00937238/set_proxy.sh` 会 exit 5，命令之间用 `;` 不用 `&&`。
- **push 大小**：单次约 80 KB 以上容易 403，拆小提交。
