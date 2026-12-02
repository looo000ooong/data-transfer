# p60 将短 decode 的绑定优化扩展到长 decode

p59 的显式绑定稳态 P4 为 13.99 µs、P5 为 14.22 µs，分别比同脚本公开入口省 2.38/3.55 µs，同批 CANN 比值为 1.158×/1.151×。八例精度和输出契约全过。显式绑定适用于稳定输入存储，普通入口维持 p58。P6 公开入口同轮 22.61 µs、CANN 18.97 µs（0.842×），按该分母达 0.9× 需要约 1.53 µs。P7/P8 同 shape 而分母不同，先以稳定配对样本确认差距。

## 候选

`p60_long_decode_fast` 从 p59 通过的源码生成。对 P6–P8 的单 query、32768 列、K=512、连续 bf16 输入、fp32 权重和 int32 lengths、默认 mask 与 offset=0，按设备绑定现有 score 与独立 top-k。仍为两次设备提交；K 的列分片、score 写回和全行 selector 沿用原逻辑。每次新分配 logits 和输出，读取调用方当次的 lengths。其他输入走原公开入口，P4/P5 显式绑定仍可使用。

WSL `wyl` 的 TileLang `b1950fcb` 已用替代 JIT 调用核对 P6–P8 共用 shape 的值传递和两个绑定参数。新旧输出持有不同存储，原地更新的 lengths 传入下一次调用。非连续输入、整数 lengths 与 offset 走原分派。已有同版编译器的 P6 独立 selector ASC 位于 `/tmp/indexer-p50/p48_control-P6.asc`；p60 沿用已知 device kernel。设备正确性、性能和默认路径的细小分派开销待上板检查。

```bash
cd dsv41-indexer/todo/p60
OUT=$(mktemp -d /tmp/indexer-p60.XXXXXX)
python build.py "$OUT/sources"
for i in 6 7 8 1 2 3 4 5; do
    python ../p40/validate.py "$OUT/sources" "P$i" p59_prepared p60_long_decode_fast \
        >"$OUT/P$i.log" 2>&1
done
for name in p59_prepared p60_long_decode_fast; do
    python check_lengths.py "$OUT/sources/$name.py" >"$OUT/$name-lengths.log" 2>&1
done
```

- P6–P8 测公开入口的同轮配对 p50/p90，记录设备绑定预热后样本。先保证独立精度、保留旧输出、原地修改可见长度及非连续 K 的回退都正确。用同设备轮替两种方案重测；如果 CANN 延迟差别再次明显，记录实际 kernel 名和运行身份。
- 另用 [单次入口驱动](../p43/profile_case.py) 采干净的 P6 基线和候选完整调用 trace，记录两个设备段和主机提交间隔。用 `--cann` 采同输入标杆。单次 trace 的 gap 和正常循环的 p50 分开报告。
- P1–P5 仍做完整回归，P4/P5 尤其核对加了长分派后的普通入口开销。P3 保持原融合核和精度对照，0.9× 临界值以同批多次样本更新。

回传 `ROUND_p60.md`、`RESULT.md`、P1–P8 的原始样本、两版源 SHA256、设备与 TileLang/CANN 身份、P6 trace 路径及长度更新/回退校验。
