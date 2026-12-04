# p81 短 decode 与 PR33 迁移验证

基线为 `p80_live_qresident`。P2/P3 已晋升，P4/P5 仍有小幅差距。p81 先测可直接兑现的调用开销，再区分 PR33 的数据类型收益和同任务组织收益。第一轮只跑 P4/P5。

## PR33 decode 的差异

PR33 按 K 列切分 Cube 工作，每个工作核保持 Q 在 L0A。向量归约把 score 直接打包成 16 位排序键，经 GM 地址中转并用 L2 驻留提示，AIV 在同一次 mixed kernel 内用跨核同步接着做两轮 radix。这样合并了两次提交，也减少了中间 score 的字节数。P4/P5 都是每行 2048 key，直接做单行 top-k。8 分片局部 top-k 加一次归并只用于小 batch 长行，P7 命中。PR33 返回索引、按 BF16 排名，p80 返回索引和 FP32 分数，跨接口时延只作诊断。 [PR33 decode 源码](https://github.com/yangsichan/tilelang-asc/blob/7fbf0b36403fc56eb9c1998a8e1fb278a1820bd7/examples/ascend/lightning_indexer_fwd/decode.py)

## 上板顺序

在同一张 950PR 上沿用 p80 的 TileLang/CANN 构建。从 `data-transfer` 根目录运行：

```bash
OUT=$(mktemp -d /tmp/indexer-p81.XXXXXX)
bash dsv41-indexer/todo/p81/run.sh "$OUT"
```

1. **原接口 P4/P5。** 复用 p59 的脚本，同输入交错测 p80 正式入口、`prepare_short_decode`、CANN，验证输出所有权与原地更新。若提前绑定就能稳定反超，先评估调用方是否能复用同一组输入存储。
2. **PR33 P4/P5。** 先用独立参考验证合法索引和 BF16 排名，再交错测 `fp8_native`、`fp8_tile256`、`bf16_tile256`。后两版的输入数值、tile、stages、单 K L0B 槽、排名和输出一致，可隔离 dtype 差异。`fp8_native` 用 PR 原分块和缓冲，用来对照原报告。只对原生 FP8 和 BF16 控制补少量 `msprof op`，返回 task duration 与原始样本。脚本可用 `PR33_CHECKOUT` 复用固定提交的 checkout。
3. **长 decode 按需追加 P7。** 若同一次提交的诊断有价值，在新目录用 `--long` 单跑 P7。直接比较同一 BF16 底座上的八分片和不分片。现有独立分片方案曾因归并和索引恢复开销明显变慢，需验证 PR33 同任务归并能否消掉这笔代价。 [p53 对照](../../ROUND_p53.md)

## 本机预验证和迁移判定

WSL 用 TileLang `f31c019d` 已生成 P4/P5/P7 对照 ASC，核对了 BF16 MMAD、Q L0A 和显式 K L0B 地址。BF16 的 N256×K128 单槽已占 64 KiB，直接照搬原版双槽会超预算，因此 dtype 配对的两版都用单槽。P5 的非仿射缓冲告警保留在日志中。 [L0B 容量](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/programug/pyptoopdevg/docs/en/tutorials/appendix/trouble_shooting/conv.md)

回传正式入口和绑定版的原始 p50/p90，两种 dtype 的精度与配对样本、工作机 ASC、设备/构建信息及 task duration。若 BF16 融合仍有稳定余量，下一轮才迁移单次提交与跨核同步，恢复 FP32 排名、FP32 分数、有效长度与 padding。只有完整接口的精度和 P1–P8 回归通过才考虑晋升。P4/P5 的迁移不依赖 P7 分片是否胜出。
