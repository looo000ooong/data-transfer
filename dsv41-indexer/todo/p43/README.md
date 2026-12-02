# p43 统一候选和实卡性能复盘

按照 `tilelang-mlir-ascend` 的 `harness-analysis`、`harness-develop` 与 `tilelang-ascend-generation` 工作流，把正确性、完整调用设备耗时和专项流水诊断分别绑定到同一个实际构建。p43 先收集决定优化方向所需的证据。P1–P8 均为正式用例。

## 历史证据与当前基准

- causal score 剪枝、M-split 与 UB 行驻留分别减少了实际 tile 数、跨 AIV 交接或 GM 往返。p41 的 UB 版本达到 P2 **237.02 µs**、P3 **457.97 µs**，距同轮 CANN **19 / 65 µs**。这是当前最可信的融合路线。旧 p37 全表仍含已知奇数行错误，p41 融合模块的 decode 则用了 mixed 回退，两套比值需重新统一。
- p38 的 head 全展开明显退化，单项压缩、索引转换和 DMA 缩短多次只改善组件或持平。p40 offset 成功生成不同 stage，端到端持平。p42 的三种 AIV 限域写法停在 lowering，尚无隔离空 barrier 的实卡 A/B。
- p42 把 p36 独立组件时间从 p41 融合墙钟里相减，涉及不同布局、工作分配和版本，无法得到 top-k 暴露时间。这个数字退出决策依据。P4/P5 的 3 倍差距也不能凭历史表归因于 launch，要同机复测修复后的 p37 回退、融合候选与 CANN。 [p41](../../ROUND_p41.md) · [p42](../../ROUND_p42.md) · [机制历史](../../EXPERIMENTS.md)

## 生成并做独立正确性检查

```bash
source /home/w00933195/env.sh
cd dsv41-indexer/todo/p43
OUT=$(mktemp -d /tmp/indexer-p43.XXXXXX)
export TILELANG_CACHE_DIR="$OUT/cache"
python build.py "$OUT/sources"
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" q_flat hybrid >"$OUT/P$i-check.log" 2>&1
done
```

`q_flat` 只修当前交付版的大 score Q 搬运。`hybrid` 在此基础上对已验证的 P2、P3 分派至 p41 M-split UB，其余六例走同一修复后的交付路径。它们是本轮验证候选。回报 P1–P8 独立精度以及 P2/P3 的 NaN scratch 检查，旧脚本打印的 Python 摊销时间作为兼容列留存。

## 八例设备时间和实卡诊断

1. **冻结完整调用计时边界。** 固定 TileLang/ACLNN 二进制和实际入口、卡与频率规则、缓存/flush 协议、dtype/layout、预处理输入、预热与采样数。各方使用相同 fake-quant 输入与长度。预编译、输入预处理和已可缓存的 CANN metadata 在窗口外，算子必需初始化、mask、score、top-k、后处理设备任务计入。与项目已冻结协议不同的新口径单独给出同轮三方基线。
2. **逐例采集设备原始时序。** msprof 的设备任务时间可直接测用例。完整调用按同一次调用的必要阶段选取设备区间，报告区间并集长度以及首尾 span，后者包含设备上的阶段空档，两者注明口径。按 kernel 名、stream、task/launch 序号核对全部阶段，保留原始表和样本。若使用 harness 的正式评测入口，接入 `harness-develop/scripts/torch_npu_measure.py` 与 `profile_parser.py`，沿用冻结的设备区间并集协议及阶段覆盖检查。P1–P8 分别给出候选、CANN 和差值，勿用热身、host 摊销或专项重放时长顶替设备时间。
3. **另采专项诊断。** 使用实际安装工具支持的 `msprof op` / `msopprof` 功能，选择真实 kernel 与 launch 序号。MSTX 绑定验证通过时可用以下入口。`--launch-count` 和 kernel 过滤按该版本的实际命中选择，双 launch 逐个保存指标，再用完整调用 trace 对齐。PipeTimeline 或多指标重放用于定位，不混进验收计时。仿真可以暂缓。

```bash
msprof op --help >"$OUT/msprof-op-help.txt"
msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory \
  --mstx=on --mstx-include=harness_target --launch-count=1 \
  --replay-mode=kernel --output="$OUT/P3-fused-diagnostic" \
  python profile_case.py "$OUT/sources/hybrid.py" --case P3 --mstx
```

上例是融合路径的诊断模板，参数以安装版本为准。CANN 采集用同一 worker 加 `--cann`。MSTX 不可用时，去掉脚本和工具两边的 MSTX 参数，按实际 kernel 名与已核对的 launch skip 选择。详细参考 harness 的 `harness-develop/references/{torch-npu-measurement,onboard-diagnostics,evaluation-runner}.md` 和 `harness-analysis/references/{operator-diagnosis,device-profile}.md`。

## 用数据选择后续优化

| 用例 | 首要证据 | 下一项结构实验 |
|---|---|---|
| P1 | 修复后的单段 score、恒等 top-k 与完整调用 span | 如果第二次 launch 或物理补齐占主导，给 `C<=K` 做单 kernel，直接写有序索引和按 length 填尾的 score，只计算实际 C |
| P2/P3 | 同构建的 M-split UB 设备时间、AIV Vec 忙时、score/top-k 的实际指令段、Cube/Fixpipe wait | 先去掉仍存在的 host scratch 和扩展长度元数据做独立 A/B。若 top-k 是关键段，尝试只细化第 K 名所在桶并提前收缩候选，按实际 Vf 指令和扫描元素比较。历史的四遍全量 radix 有反例 |
| P4/P5 | 两个 standalone kernel 的设备时间、launch 间隙、必要辅助 kernel、B=16 的核分配 | 若间隙/选择启动占主导，验证短 K 的 decode 专用融合与分派，保住多 batch 并行度 |
| P6/P7/P8 | 逐例记录长 K score、选择、区间 span 和频率，P6 单列噪声复测 | 优先保住近 CANN 的路径。仅在选择阶段仍有明显可回收工作量时试分段 top-k 或降低数据搬运 |

一次只选择能解释主要差距的一项改动。通过独立参考后再按同轮 P1–P8 测收益。回传候选源码与哈希、完整命令、设备/版本、逐例样本、真实 kernel 映射、原始 msprof 导出、覆盖与失败项，以及能对应到源码的瓶颈判断。
