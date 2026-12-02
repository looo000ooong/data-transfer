# p48 P1 删除 lengths 打包，P3 采集向量阶段

[p47](../../ROUND_p47.md) 确认 P1 融合精度通过。设备 busy 15.38 µs 含 2.62 µs 的 BroadcastTo，融合核单路约 12.76 µs。当前入口 p50 30.85 µs，慢于原 hybrid 的 25.61 µs。缓存版 24.98 µs 仅用于辨认重复打包成本。设备 busy 与 Python 摊销分别比较，p45 的旧设备样本只作参考。

## P1 直接读取实时 lengths

`build.py` 从实测通过的 P1 生成对照 `p1_identity` 和候选 `p1_live_lengths`。候选删除 host 扩展打包，通过 M-split 让每个 AIV 从 GM 读自己的一个 int32，然后沿用恒等输出与填尾。

WSL TileLang `b1950fcb` 的 8 行、1 block lowering 已生成两条 4 字节 GM→UB DMA，源地址相差一个 int32，输出位于容器 `/tmp/p48-p1.asc`。该结果仅验证生成代码，尚未执行 950PR。

```bash
cd dsv41-indexer/todo/p48
OUT=$(mktemp -d /tmp/indexer-p48.XXXXXX)
python build.py "$OUT/sources"
for i in 1 2 3 4 5 6 7 8; do
    python ../p40/validate.py "$OUT/sources" "P$i" p1_identity p1_live_lengths >"$OUT/P$i.log" 2>&1
done
```

- 首先核对 4 字节 GM→UB 搬运在 950PR 上的实际对齐与访问范围。测试相邻行长度不同、0/1/63/64/255/256、同一 lengths tensor 原地修改后重跑、多个独立 lengths tensor。每次都校验值、升序索引和无效槽。
- 指针缓存无法区分原地修改或 allocator 地址复用，保留为诊断用例。若短 DMA 被编译器或设备拒绝，保留首个错误。备选是由调用方显式提供可复用的打包 lengths，并按实际是否可复用报告一次打包成本及稳态耗时。
- 对照同轮采设备实际任务，核实 BroadcastTo 是否消失，并确认 P1 端到端是否兑现。若 P1 仍慢，记录辅助转换、主机间隙与混合核单段时长。

## P3 向量工作

延续 p47 的未完成采集。按 Harness 的 `ascend950-device-profiling` 流程，在 P3 的同一混合核里映射 score epilogue 与 selector 的 histogram/refinement/compaction。记录采样覆盖、阶段耗时、活跃向量 lane；缺指令时序则保留工具输出并用同布局单变量探针。采完再选减少向量操作的候选。P2 保留 UB 融合对照，P4–P8 保留各自 decode 入口，八例均需记录独立精度和同轮耗时。
