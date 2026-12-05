# DeepSeek V4.1 Lightning Indexer 最优公开算子

交付入口为 [delivery/indexer_topk.py](delivery/indexer_topk.py)，基于截至 p96 回传已晋升的 p90/p83/p82/p80 组合。保留仓库目录结构即可使用，入口直接导出历史实测的调用函数。目标设备为 Ascend950PR，TileLang 为 `f31c019d7791c4d5c353ae34cc908ab1a7d7835c`，性能 baseline 为 CANN 9.2 `LightningIndexerV2`（`li920`）。

## 接口

将 `dsv41-indexer/delivery` 加入 Python 模块路径，使用以下公开入口。

```python
from indexer_topk import indexer_fwd_v41_topk, indexer_fwd_v41_topk_batched

indices, values = indexer_fwd_v41_topk(q, k, weights, lengths, topk=512)
indices, values = indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512)
```

单 batch 的输入为 BF16 Q `[S, 32, 128]`、BF16 K `[C, 128]`、FP32 权重 `[S, 32]` 和 int32 可见长度 `[S]`。多 batch 接口在各输入前增加 batch 维。Q/K 的 FP4 fake-quant 由调用方完成，算子接收处理后的 BF16 张量。两入口默认 `apply_mask=True`、`offset=0`。输出为 int32 升序索引和对应 FP32 分数，不足 top-k 的位置填 `-1/-inf`。P1 使用 `topk=256`。

## P1–P8 路径与历史实测

以下是 p90 晋升回归中交付组合与 CANN 的同例配对数据，单位为 µs。八例精度均通过。P2 当时遇到设备报错后在另一张卡单独配对重跑。p97 会对新交付入口在同一张卡上重新验收。[p90 结果与原始样本](runs/p90-develop/RESULT.md)

| 用例 | B × S / 压缩 key 数 | 公开算子路径 | 交付 p50 / p90 | CANN p50 / p90 | p50 CANN ÷ 交付 |
| --- | --- | --- | ---: | ---: | ---: |
| P1 | 1 × 512 / 256 | p80，256-key 专用融合核，直接输出 top-256 | 15.22 / 15.82 | 18.41 / 19.54 | 1.21× |
| P2 | 1 × 4096 / 2048 | p80，N128，Q 驻留、八行共享 K，融合 score 和精确 FP32 top-k | 201.71 / 202.16 | 216.57 / 217.80 | 1.07× |
| P3 | 4 × 2048 / 2048 | p90，N128 融合，两轮 7 位定位阈值桶，桶内 FP32 精排 | 354.79 / 356.91 | 365.85 / 367.66 | 1.03× |
| P4 | 1 × 1 / 2048 | p82，短 decode 单提交，精确 FP32 top-k | 15.62 / 16.07 | 17.01 / 19.60 | 1.09× |
| P5 | 16 × 1 / 2048 | p83，短 decode 16 行分工，单提交精确 FP32 top-k | 15.34 / 15.77 | 16.77 / 17.40 | 1.09× |
| P6 | 1 × 1 / 32768 | p80，长 decode，score 与 top-k 两次提交 | 18.62 / 19.08 | 18.50 / 19.32 | 0.99× |
| P7 | 1 × 1 / 32768 | p80，同一长 decode 路径 | 18.82 / 19.15 | 18.57 / 19.13 | 0.99× |
| P8 | 1 × 1 / 32768 | p80，同一长 decode 路径 | 18.66 / 18.88 | 18.49 / 19.18 | 0.99× |

P3 在专测中为 353.62–354.35 µs，独立进程 CANN 为 362.53–362.66 µs。P6–P8 的公开路径仍在 CANN 附近，八例全部领先的目标尚未达到。[P3 独立进程样本](runs/p90-develop/raw/cann-cold-probe.log)

## p96 长 decode 融合验证

p96 将 PR33 的打包字节筛选用于八个局部选择和最终归并，恢复完整 FP32 排名、分数与并列行为。P7 精度通过，工作机 ASC 和本机 WSL 哈希一致。

| P7 同卡两轮 p50（µs） | 轮 A | 轮 B |
| --- | ---: | ---: |
| 已晋升公开入口 | 19.10 | 18.54 |
| CANN | 17.79 | 18.52 |
| p92 预绑定 | 14.99 | 15.04 |
| p96 预绑定 | **13.30** | **13.04** |
| p96 公开入口 | 20.89 | 20.44 |

p96 预绑定较 p92 快 11%–13%，设备 PMU task 从 18.34 降到 16.90 µs。该测试在计时前绑定工作区、视图和输出，公开入口仍慢于已晋升路径，故 p96 继续作为候选。P6/P8 暂无 p96 实卡数据。[p96 实卡回传](runs/p96-develop/RESULT.md)

## 交付验收

从 `data-transfer` 根目录在同一张健康卡运行。

```bash
bash dsv41-indexer/todo/p97/run.sh /tmp/p97-delivery
```

按 [p97 TODO](todo/p97/README.md) 回传八例独立参考精度、两轮 p50/p90、原始样本和同构建 ASC。上表是历史实测，p97 验收结果待回传。早期仅 score 的 C2/C5 见 [历史交付说明](https://github.com/looo000ooong/data-transfer/blob/6a97573a30615a9302ecc7ae1a9f5dbb2067bb32/dsv41-indexer/DELIVERY.md)。
