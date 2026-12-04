# p78 最速验证 PR33

本轮转向复现 PR33。先在现有 950PR 上只测 P3，用同一套 PR33 分块分别运行原生 FP8 和仅改 Q/K 存储类型的 BF16。两版使用相同的数值、单位 scale、28 个 AIC、短前缀快路和 BF16 排名，只返回索引。这样先量出该分块下 FP8 输入和 Cube 类型的实际收益，再用 BF16 对照估计这套实现搬回我们平台的潜力。

本轮是诊断，不沿用 p77 分流方向。p77 修复了专项精度，但 P3 慢 4.7%–5.2%，仍未晋升。PR33 的接口和我们现有的 FP32 排名与分数输出有差异，成绩单列。通过此轮诊断无需立刻测 P1–P8。

## WSL 预验证

原版代码固定为 [PR33 `7fbf0b3`](https://github.com/yangsichan/tilelang-asc/pull/33)。在现有 TileLang `f31c019d` 干净构建上，两版已生成 P3 ASC。两边都是 M256×N128×K128，Q 常驻 L0A，已核对原生 FP8 和 BF16 的 MMAD 类型。lowering 对 `prod` 和 FP8 的 `dots` 报非仿射缓冲版本告警，日志保留。实卡先通过抽样精度再计时。

| P3 ASC | SHA256 |
|---|---|
| FP8 | `c97f6a0cbaa3c58da811fec62e108efeba1b7595c968200f37041154de1e10cb` |
| BF16 | `01e5b3453123e1b879f48bd050b6eea44475bab697c39565f5dfff3016e1175f` |

## 工作机

在同一张 950PR 上沿用 p74 的 TileLang 构建。从 `data-transfer` 根目录运行：

```bash
OUT=$(mktemp -d /tmp/indexer-p78.XXXXXX)
bash dsv41-indexer/todo/p78/run.sh "$OUT"
```

脚本拉取固定的 PR 提交。若工作机已有该提交，可设置 `PR33_CHECKOUT` 指向现有 checkout。脚本生成两份 ASC，用独立 CPU 参考抽查短前缀、跨 512 边界和长行，比较按 BF16 排名的分数集合与合法索引。随后交错计时并采少量 `msprof op` 汇总，便于拿设备 task duration 对照 PR 的 950DT 报告。保持样本稳定并优先回传两版 P3 的原始样本、精度、ASC、设备与实际构建信息。BF16 若编译或精度失败，保留原因和 FP8 结果。无需采时间线。
