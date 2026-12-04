# p80 将八行复用接入 P2/P3，验证动态长度

p79 在标准 P3 上快 9.4% 并追平 CANN。p80 用同一个 BF16 M256×N128×K128 内核覆盖 P2/P3，保留八条 query 共享 K、Q 常驻 L0A、精确 FP32 排名、FP32 分数、升序索引和 `-1`/`-inf` padding。P1 和 P4–P8 沿用当前分发。

候选通过原有 prefill 入口接收实时 `lengths`。每组八行的最大可见长度决定要处理的 K tile，各 AIV 再按自己负责行的长度输出。对大于 512 且非 64 对齐的行，仅在精确选择前屏蔽最后一个向量的无效 lane。测试须覆盖零长度组、组内长度差异、原地更新、全负/混合权重、全零分数及近并列。

## WSL 预验证

TileLang `f31c019d` 已生成 P2/P3 ASC。两例都能看到 K 循环外的一次 Q L0A 搬运、BF16 M256×N128×K128 MMAD、组级和行级 `Lengths` 读取及精确整数 histogram。`prod` 的非仿射缓冲版本告警仍在，实际同步、精度和时延以工作机回传为准。

| ASC | SHA256 |
|---|---|
| P2 | `9fc381aecead970261c9243cfc4fd9d07bc93a00c3804c447157f3d89ee1eda8` |
| P3 | `9a6dc48e13811209dcbf3c9f1469344a10ea2ee38782a9208281cd1bf0d74bdb` |

## 工作机

沿用同一张 950PR 和 p79 的实际 TileLang/CANN 构建。从仓库根目录运行：

```bash
OUT=$(mktemp -d /tmp/indexer-p80.XXXXXX)
bash dsv41-indexer/todo/p80/run.sh "$OUT"
```

先跑 P2/P3 动态边界与有符号精度，再跑两轮同卡交错计时。P2 同环对照当前最优、p76 和 CANN。P3 同环对照当前最优、标准长度 p79 和 CANN，以量化 live lengths 的开销。失败时回传首个坏行和 ASC。若精度通过且收益稳定，用新目录加 `--full` 跑完整 P1–P8 回归，其中 P2/P3 已在前段覆盖。回传原始 p50/p90 样本、精度、ASC、lowering 日志与实际设备和构建信息。只有八例回归完成后才考虑晋升。必要时才加少量 `msprof op` 汇总，无需采时间线。
