# p75 验证 prefill 的向量乘加

p74 精度和 P2/P3 边界全过。干净构建下，P3 两轮是 445.84/446.92 µs，对 CANN 396.40/397.03 µs。P2 是 240.13 对 217.93 µs。P3 的三 K 槽和独立 AIV 分支已经在工作机 ASC 出现，同构建 stage3 仍比 stage2 快约 4%。本轮继续用同构建的 `p70_p2_n256_stage3` 作对照。

`p75_vmula` 只改 P2/P3 的加权归约。每个 head 广播一次权重，内层用 `vmula` 取代乘法和加法。候选保留 tile、行分派和 top-k。FMA 改变舍入，回归须核对结果集合和值。

## WSL 预验证

用干净构建 `f31c019d7791c4d5c353ae34cc908ab1a7d7835c` 生成 P2/P3 ASC。两例都生成了 `simd_inst::vmula`。与同版本 WSL 对照核对，Q/K DMA、GEMM、Fixpipe 及等待语句数一致，K L1 索引仍为 P2 `& 1`、P3 `% 3`。实际重叠、舍入及延迟交给工作机测量。

| ASC | SHA256 |
|---|---|
| P2 | `2933dff2f35e099bae6ed9ac4ad52137fd6868093c958f9e3a874200238f40c5` |
| P3 | `377029217ce6aad2ad4a1bb3afb899e586eeac54d5a7fe237daa2fe2383a322d` |

## 上板

用 p74 的干净构建与同一卡。从 `data-transfer` 根目录执行：

```bash
OUT=$(mktemp -d /tmp/indexer-p75.XXXXXX)
bash dsv41-indexer/todo/p75/run.sh "$OUT"
```

先回传两轮 P3 原始样本和 p50/p90、精度、同构建 ASC 与 lowering 日志。P3 两轮有稳定收益才另建输出目录，带 `--full` 运行 P2/P3 边界和 P1–P8 同环精度及性能回归。需要定位收益时才加同卡 `msprof op` 汇总。既有全负 score 问题独立测，留存错误日志与首个坏结果：

```bash
python dsv41-indexer/todo/p75/signed_probe.py \
  "$OUT/sources/p70_p2_n256_stage3.py" >"$OUT/P3-signed.log" 2>&1
```

这个 fixture 的首行有 1024 个可见 key，预期选到一个 `-1` 和任意 511 个 `-2`。它用于确认已知漏选，p75 的乘加改动没有改选择器。回传 `$OUT` 和设备、工具链信息。
