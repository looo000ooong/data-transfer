# p79 验证 PR33 的 BF16 分块能否保住原输出语义

p78 同卡测得 PR33 分块下 BF16 197.80 µs、FP8 145.25 µs，两版都只返回索引且按 BF16 排名。p79 只测 P3，把 PR33 的八条 query 共享 K 和 Q 常驻 L0A 搬进 BF16。保留 FP32 排名、FP32 分数、升序索引和尾部 `-1` / `-inf`。可见 key 不超过 512 的行也实际打分。

`p79_bf16_qresident` 沿用 p78 的 M256×N128×K128 和 p76 的精确 FP32 整数排序键，再从原始 FP32 score 取值。保留两个对照。当前最优 `p70_p2_n256_stage3` 用于衡量当轮实际差距，`p76_exact_radix` 提供同一 FP32 选择算法的对照。两个候选均用原始 P3 测试输入与 CANN 交错计时。p79 是标准 P3 因果长度 `1…2048` 的定向验证，任意动态长度和 P1–P8 晋升回归留到确认有收益后。

## WSL 预验证

TileLang `f31c019d` 已成功生成 P3 ASC，SHA256 为 `052dc32b6c4a3e4fbd2ba7160621b39fd6e85e18c9089591cc8f3085d39b69e3`。检查到 Q 的 `asc_copy_l12l0a` 在 K tile 循环外，循环内为 BF16 MMAD 256×128×128。两个 AIV 有精确整数 histogram，内核实际包含 `int32` 索引与 `float` 值两个输出。lowering 对 `prod` 的非仿射缓冲版本告警仍在，实卡精度与性能待确认。

## 工作机

固定一张 950PR 卡，沿用 p78 构建。从 `data-transfer` 根目录运行：

```bash
OUT=$(mktemp -d /tmp/indexer-p79.XXXXXX)
bash dsv41-indexer/todo/p79/run.sh "$OUT"
```

回传两轮原始样本和 p50/p90、独立参考精度、`P3.asc`、lowering 日志、设备号与实际 TileLang 构建。若精度失败，保留第一处坏行和 ASC。若候选稳定提速，只额外补候选和 p76 对照的 task duration、GM→L1 字节、MTE1、MTE2、Fixpipe 和 AIV Vec 汇总，先判断复用收益是否保住。工作机无需采时间线。候选暂不替换当前最优。
