# DeepSeek-V4.1 Indexer 调优交接说明（新设备版）

目标：在一台**全新的 Ascend 设备**上继续调优，不复用旧机器的目录、环境变量或进程。
下面只说明需要哪几个仓、每个仓怎么用、指标怎么测。

建议先定义五个变量，后文都用它们：

```bash
export TL=<tilelang 仓路径>          # PR #34 所在仓
export OT=<ops-transformer 仓路径>   # baseline 所在仓
export DT=<data-transfer 仓路径>     # 历史工作与交付
export HARNESS=<harness 仓路径>      # Operator Harness
export WS=<harness 工作区路径>
```

---

## 0. 需要哪几个仓

| 仓 | 地址 | 用途 |
|---|---|---|
| tilelang | `https://github.com/looo000ooong/tilelang.git` | PR #34 的 kernel 与 host 入口 |
| ops-transformer | `https://gitcode.com/cann/ops-transformer.git` | **baseline**：CANN `LightningIndexerV2` 的源码与 torch 扩展 |
| data-transfer | `https://github.com/looo000ooong/data-transfer.git` | 历史轮次、当前交付、实验记录 |
| tilelang-mlir-ascend | `https://github.com/tile-ai/tilelang-mlir-ascend.git` | Operator Harness（`harness` 分支） |

注意：baseline **不是** CANN toolkit 本身。CANN 只提供编译器和运行时；
`LightningIndexerV2` 的算子实现、host 接口和 torch 扩展都在 ops-transformer 仓里。

当前交付的 PR #34 版本是 tilelang 仓 `ascend/lightning-indexer-v41` 分支的
commit `84c4bab5`。分支头可能已经前进；用新头时务必重新跑精度和计时。

---

## 1. tilelang 仓与 PR #34 用法

### 1.1 取代码

```bash
git clone https://github.com/looo000ooong/tilelang.git "$TL"
cd "$TL"
git checkout 84c4bab5          # 本次交付/实测的版本
# 或跟踪分支头：
# git checkout ascend/lightning-indexer-v41
```

PR #34 的内核包在：

```
examples/ascend/lightning_indexer/
  __init__.py      # 导出 indexer_fwd_v41_topk / _batched / prepare_short_decode
  indexer.py       # host 入口与 shape 分派
  _kernels.py      # AscendC kernels（score / topk / prefill / short decode）
```

### 1.2 构建

按 tilelang 仓的 Ascend 构建说明构建（CMake + ninja + CANN）。两个注意点：

- PR #34 的新代码在重建时可能需要 CANN 9.3 的 bisheng（新 flag
  `--cce-disable-device-cvlink-mmap`）；CANN 9.2 的 bisheng 不认这个 flag。
- 本次 vendored 的 `84c4bab5` 已在 CANN 9.2 下验证可编译运行；如果只是用
  vendored 版本，不必强制 9.3。

构建完成后，`PYTHONPATH` 指向仓根，日志会打印
`Loading tilelang libs from dev root: <repo>/build`。在仓根直接 `import tilelang`
会优先加载仓里的 `build/lib`，不是 site-packages。

### 1.3 调用

```python
import sys
sys.path.insert(0, "<TL>/examples/ascend")
import lightning_indexer as m

indices, values = m.indexer_fwd_v41_topk(q, k, weights, lengths, topk=512)
indices, values = m.indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512)
```

单 batch 输入：

- Q：BF16 `[S, 32, 128]`
- K：BF16 `[C, 128]`
- W：FP32 `[S, 32]`
- lengths：int32 `[S]`

多 batch 在各输入前加 batch 维。Q/K 的 FP4 fake-quant 由调用方先做。
输出为 int32 升序索引 + FP32 分数，不足 topk 填 `-1/-inf`。

data-transfer 的交付目录里也 vendored 了一份同样的包，可以直接：

```python
sys.path.insert(0, "<DT>/dsv41-indexer/delivery")
from indexer_topk import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched
```

---

## 2. Baseline 仓与用法

Baseline 是**单独的 ops-transformer 仓**，不是 CANN toolkit：

```bash
git clone https://gitcode.com/cann/ops-transformer.git "$OT"
cd "$OT"
git checkout master          # 本次参考版本 d16a86ff3
```

要用的算子目录是**顶层**的：

```
attention/lightning_indexer_v2/
  op_host/        # host 接口、metadata
  op_kernel/      # AscendC kernel
  torch_extension/  # torch 扩展，安装后模块名 cann_ops_transformer
  examples/ tests/ docs/
```

不要用 `experimental/attention/lightning_indexer_v2`：那个只支持 arch22
（910B/910_93），文档明确说不支持 950。

构建/安装按仓内说明走。torch 扩展在首次 import 时也会通过
`torch.utils.cpp_extension` JIT 构建，需要：

- `ninja` 在 `PATH` 上；
- `CXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11`（默认 `c++` 可能是 g++-9，不认 C++20）；
- 一个可用的 CANN toolkit 作为编译器和运行时。

安装好后模块名是 `cann_ops_transformer`。核心调用：

```python
import cann_ops_transformer as c

md = c.lightning_indexer_metadata(
    32, 1, 128, K,
    batch_size=B, max_seqlen_q=S, max_seqlen_k=C,
    layout_q="BSND", layout_k="BSND",
    mask_mode=3 if S > 1 else 0,
    cmp_ratio=r if S > 1 else 1,
)

def baseline_call():
    return c.lightning_indexer(
        q, k, w, K, metadata=md, max_seqlen_q=S,
        layout_q="BSND", layout_k="BSND",
        mask_mode=3 if S > 1 else 0,
        cmp_ratio=r if S > 1 else 1,
        return_value=1,
    )
```

要点：

- baseline 的 K 形状是 `[B, C, 1, D]`；我们的入口是 `[C, D]` / `[B, C, D]`。
- baseline 是 **score + topk 融合**的单个 kernel；不要拿它当逐元素 score 参考。
- prefill（S>1）用 `mask_mode=3`、`cmp_ratio=r`；decode（S=1）用 `mask_mode=0`、
  `cmp_ratio=1`。
- 输入先做 FP4 fake-quant：`q = fp4_fake_quant(q)`、
  `k = fp4_fake_quant(k[:, :, 0, :])`。
- 物理 key 数按 `C = L // r`，不是原始 L。

### 2.1 P1–P8 形状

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

---

## 3. 性能怎么测（内核口径）

### 3.1 单 kernel：do_bench msprof

ours 和 CANN 用同一个 `do_bench(..., backend="msprof")`，只统计设备内核时间：

```python
from tilelang.profiler import do_bench

fn(); torch.npu.synchronize()
t_ours = do_bench(fn, backend="msprof", warmup=25, rep=100,
                  early_stop_baseline=None) * 1000   # ms -> µs

baseline_call(); torch.npu.synchronize()
t_cann = do_bench(baseline_call, backend="msprof", warmup=25, rep=100,
                  early_stop_baseline=None) * 1000
```

`do_bench` 自己做 warmup、自动决定 repeat，并过滤它插入的 cache-flush kernel；
每次调用重新分配输出。单 kernel 算子（P1–P5、CANN 的 `LightningIndexerV2`）用它即可。

### 3.2 多 kernel：必须用 msprof op 复核

**重要坑**：tilelang 的 msprof 解析器按 kernel 名聚合；同名 kernel 如果既有 AIC
记录又有 AIV-only 记录，只取 AIC（`dur_list = aic_list or aiv_list`），AIV-only
的 kernel 会被丢掉。

PR #34 的长 decode 是两次提交，score 和 select 都叫 `main`，select 是 AIV-only。
`do_bench` 会把 20.24 µs 低估成 8.8–9.0 µs。必须用 `msprof op` 读每次 launch 的
`OpBasicInfo.csv`，把同名 launch 逐个相加：

```bash
msprof op --aic-metrics=PipeUtilization \
  --kernel-name=main --launch-count=<N> --replay-mode=kernel \
  --output=<out_dir> python <your_script.py>
```

```bash
# 每个 launch 一个目录，读 Task Duration(us)
for f in $(find <out_dir> -name "OpBasicInfo*.csv"); do
  echo "$f"; cat "$f"
done
```

判据：如果 `both < max(score, select)`，一定是聚合问题，不是真实重叠。

### 3.3 单 kernel PMU / timeline

```bash
msprof op --aic-metrics=Memory,PipeUtilization \
  --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel \
  python <your_bench.py>
```

解析 `OpBasicInfo.csv`、`PipeUtilization.csv`、`Memory.csv`。kernel 名通常是 `main`。
模拟器入口是 `msprof op simulator --soc-version=<SoC>`，不是靠 `LD_LIBRARY_PATH`。

### 3.4 当前结果（kernel-only，PR #34）

| case | ours µs | CANN µs | CANN÷ours | 说明 |
|---|---:|---:|---:|---|
| P1 | 15.1 | 19.5 | 1.291 | 单 kernel |
| P2 | 204.9 | 242.9 | 1.185 | 单 kernel |
| P3 | 359.3 | 417.6 | 1.162 | 单 kernel，msprof op 复核 358.13 |
| P4 | 7.0 | 11.1 | 1.588 | 单 kernel |
| P5 | 12.0 | 14.4 | 1.200 | 单 kernel |
| P6 | 20.24 | 18.1 | 0.894 | score 9.12 + select 11.12 |
| P7 | 20.24 | 18.1 | 0.894 | 同上 |
| P8 | 20.24 | 18.2 | 0.899 | 同上 |

结论：P1–P5 领先 CANN；P6–P8 由 CANN 领先约 10%。公开入口端到端 P6–P8
约 26 µs（20.24 kernel + ~5.8 host），只作参考。

---

## 4. Harness 的构建与使用

Harness 是 `tilelang-mlir-ascend` 的 `harness` 分支，**skill 驱动，不是 CLI**。

```bash
git clone https://github.com/tile-ai/tilelang-mlir-ascend.git "$HARNESS"
cd "$HARNESS"
git checkout harness        # 本次参考版本 632996e9
```

### 4.1 安装到工作区

```bash
python3 "$HARNESS/scripts/install_codex_skills.py" --workspace "$WS"
```

它会把 `assets/skills/` 复制到 `$WS/.agents/skills/`，并在 `AGENTS.md` 追加
harness 块、把 `.workspace/` 加进 `.gitignore`。

### 4.2 建项目

```bash
python3 "$WS/.agents/skills/harness-new-project/scripts/projectctl.py" \
  --workspace "$WS" --project dsv41-indexer --owner <session> create \
  --title "DeepSeek V4.1 indexer"

python3 "$WS/.agents/skills/harness-new-project/scripts/projectctl.py" \
  --workspace "$WS" --project dsv41-indexer --owner <session> add-repo \
  --name operator --source "$TL" --revision 84c4bab5
```

`add-repo` 会在 `.workspace/<id>/repos/<name>` 建 worktree，分支
`codex/<id>/<name>`。注意 `projectctl.py` 用了 `Path.is_relative_to`，需要
Python 3.9+；建议用 3.12 的 venv，不要用系统 3.8。

### 4.3 五个节点与记录

`prepare-environment → establish-baseline → port-baseline → analysis → develop`。
每个 run 目录 `.workspace/<id>/runs/<run-id>/` 有 `TASK.md` + `RESULT.md`；
port-baseline 还要 `CANDIDATE.md`、`PORTING.md`、`PRECHECK.md`、`ANALYSIS_DATA`；
交付加 `DELIVERY.md`。项目级记录：`project.json`、`PROJECT.md`、`REQUIREMENTS.md`、
`ROADMAP.md`、`STATE.md`、`EXPERIMENTS.md`、`DECISIONS.md`、`ENVIRONMENT.md`、
`BASELINE.md`。

每个 skill 的 `SKILL.md` 就是工作流和节点契约；直接读文件、按里面的步骤跑脚本即可。
`evaluate.py`、`runctl.py`、`searchctl.py` 是可选的机器校验/搜索工具；历史项目主要
手写了 RESULT，没走这三个脚本。如果要机器可校验的证据，新设备上可以补用。

### 4.4 Roofline / MFU / BWU

skill 在 `$WS/.agents/skills/ascend-roofline/`。

```bash
cd "$WS/.agents/skills/ascend-roofline/scripts"

python calculate_mfu.py --engine cube --device 950pr --device-cores 28 --cores 28 \
  --dtype bf16 --useful-ops <N> --time <T> --unit us --json

python calculate_bwu.py --csv <bytes.csv> --row <n> --column bytes --amount-unit B \
  --resource HBM --direction read+write --time-us <T> --time-scope task \
  --time-source "msprof op OpBasicInfo sum" --peak-gbps <peak> --peak-source "<SoC> HBM"
```

峰值按实际 SKU 取，不要按核数猜：

- 950PR 28 AIC：Cube bf16 378 TFLOPS、Vector fp32 23 TFLOPS。
- HBM：128 GB 档 1.6 TB/s，112 GB 档 1.4 TB/s。先确认设备 SKU。
- 机器平衡点 = Cube 峰值 / HBM 带宽；1.6 TB/s 时是 236 FLOP/B。

公式：

```
F_useful = 2·B·H·D·Σ_s cl_s          # 只计 score GEMM
MFU% = (F_useful / T) / Cube_peak × 100

D_bytes = Q + K + W + L + O + 中间张量
BWU% = (D_bytes / T) / HBM_peak × 100

AI = F_useful / D_bytes
T_floor = max(F_useful/Cube_peak, D_bytes/HBM_peak)
```

长 decode 的 `D_bytes` 加 logits 写+读 `2·B·C·4`；短 decode 加 scratch
`2·B·C·4`；prefill 融合核不加。topk 是 Vector 工作，不计入 Cube MFU，但它的
时间留在 T 里。

---

## 5. data-transfer 是以前的工作，怎么参考

```bash
git clone https://github.com/looo000ooong/data-transfer.git "$DT"
cd "$DT"
```

项目根是 `dsv41-indexer/`。

### 5.1 目录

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
  HANDOFF.md                        # 本文档
```

### 5.2 阅读顺序

1. `DELIVERY.md`：当前最优、接口、kernel-only 指标、MFU/BWU、测量口径。
2. `STATE.md`、`EXPERIMENTS.md`：p50–p97 的演进，每轮为什么晋升/不晋升。
3. `runs/pNN-develop/`：需要原始证据时看 `RESULT.md`、`raw/`、`sources/`。
4. `todo/pNN/`：只读，是用户给下一轮的指导；不要修改或覆盖。

### 5.3 当前状态与历史

- 当前交付：PR #34（vendored `84c4bab5`）。P1–P5 kernel 领先 CANN；
  P6–P8 修正后由 CANN 领先（20.24 vs 18.1 µs）。
- 历史 p90 线：P3 `p90_radix7`、P5 `p83`、P4 `p82`、其余 `p80`。
  p90 的 P6–P8 是单提交融合，kernel 约 13–15 µs，公开约 18.9 µs；
  如果新设备上 P6–P8 仍是重点，p90 的单提交路径值得对照。
- p96 是 p90 线里长 decode 最强的候选（预绑定 13.0–13.3 µs），可作对照。
- 历史数字里凡是 P6–P8 的 8.8–9.0 µs，都是 msprof 解析器丢 AIV kernel 的低估；
  正确值是 20.24 µs。新设备上不要直接沿用旧表。

### 5.4 新增一轮的约定

如果新设备上继续做轮次，按现有结构新增，不要覆盖历史：

```
runs/pNN-develop/{RESULT.md, summary.json, sources/, raw/}
ROUND_pNN.md
```

并更新 `STATE.md`、`EXPERIMENTS.md`，交付相关再更新 `DELIVERY.md`。
`todo/pNN/` 保持只读。

---

## 6. 新设备最小起步清单

```bash
# 1) 确认设备与 SKU（AIC/AIV、HBM 档位、健康状态）
npu-smi info

# 2) 取四个仓
git clone https://github.com/looo000ooong/tilelang.git "$TL"
git clone https://gitcode.com/cann/ops-transformer.git "$OT"
git clone https://github.com/looo000ooong/data-transfer.git "$DT"
git clone https://github.com/tile-ai/tilelang-mlir-ascend.git "$HARNESS"

# 3) 构建/准备 tilelang（按仓内 Ascend 构建说明）
#    然后：
export PYTHONPATH="$TL"

# 4) 跑一个 PR #34 单例（先 P6，确认能编译和出数）
cd "$TL/examples/ascend"
python -c "import lightning_indexer as m; print(m.indexer_fwd_v41_topk)"

# 5) 用 data-transfer 的 bench 脚本跑 P1–P8（如果沿用）
#    或按第 2、3 节自己构造 ours/CANN 计时

# 6) 多 kernel 的 case 用 msprof op 复核，不要只看 do_bench
msprof op --aic-metrics=PipeUtilization --kernel-name=main \
  --launch-count=2 --replay-mode=kernel --output=<out> python <script>
```

### 常见坑

- **同名多 kernel**：`do_bench(backend="msprof")` 只取 AIC 记录，AIV-only 的
  select 会被丢掉；用 `msprof op` 的 `OpBasicInfo.csv` 逐个 launch 相加。
- **缓存**：每个配置换新的 `TILELANG_CACHE_DIR`，否则缓存命中会掩盖改动。
- **设备**：不要用 `Alarm` 或忙卡；CANN baseline 对热状态敏感，冷/热可差约 9%，
  同轮 ours/CANN 要交替、反序各跑一轮。
- **计时口径**：kernel-only 和公开调用（含 Python/launch）不能混着比；报告时注明。
- **Python**：`projectctl.py` 需要 3.9+，用 3.12 venv。
- **SKU**：HBM 峰值按实际 SKU 取（1.6 或 1.4 TB/s），不要按 28 核直接假设。
