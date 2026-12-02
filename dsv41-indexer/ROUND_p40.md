# p40 轮次：显式 offset 与 CV 流水

来源：`todo/p40/README.md`（用户提供）。对照 = p39 已修 AIV 对同步的 `B_fix`；
`C_fix` = 只把外层 `T.Pipelined` 打开；`C_offset` = 在 `C_fix` 上追加
`annotations={"enable_offset": True}`。三者都保留 GM scratch 与跨 AIV 写后读同步。
工作机：162，`ASCEND_RT_VISIBLE_DEVICES=3`，TileLang `f31c019d`。

## 1. 结论先行

1. **C_offset 在本机构建上成功 lowering**（WSL `dceeb35e` 卡在 `InsertSync`，
   这里没有拒绝），并生成了真正的两 stage offset 代码：
   score(`kt`) 在 stage 1，topk(`rnd`) 在 stage 2，外层 slot 循环展开成 4 次。
2. **正确性通过**：P2/P3 的 `C_offset` 全部 pass，且额外用 NaN 污染 scratch
   连跑 3 次仍 pass；P4–P8 公共回退路径 pass。
3. **性能基本中性**：P2 `B_fix` 279.12 → `C_offset` 279.77 µs（+0.24%）；
   P3 552.19 → 550.63 µs（−0.28%）。
4. **P1 失败是既有 bug**：`B_fix`（对照组）在 P1 上被 CPU 参考判错，
   根因是 mixed 回退路径的 score kernel 奇数行 bug；p37 交付同样复现。
   与 p40 的 offset 无关。
5. **offset 没有兑现重叠的原因**：AIV 的实际执行顺序没有变（topk(g) 之后仍是
   score(g+1) 的 epilogue），且只有 `k_l1` 被双缓冲；score 行/topk 的 UB 缓冲
   仍是单版本，所以没有新增 AIV 内部并发。

## 2. Lowering 结果

### AutoSchedule

`C_offset` 的外层 slot 循环：

```python
for slot in T.serial(2, annotations={
        "enable_offset": True,
        "num_stages": 2,
        "multi_buffer_eligible": [qb.data, wb_1, qb_1.data, wb]}):
    with T.attr({"stage": 2}, "tl.schedule_unit", 1):
        for rnd in T.serial(2, ...):          # top-k
    ...
    with T.attr({"stage": 1}, "tl.schedule_unit", 1):
        for kt in T.serial(4, ...):           # score GEMM + epilogue
```

`C_fix` 只有 `num_stages=2`、没有 `enable_offset`，调度器**没有**重排：
`rnd` 仍在 `kt` 之后。`B_fix` 连 `num_stages` 都没有。因此
**`enable_offset` 才是 stage 拆分的开关**。

### LowerScheduledTIR

```python
for slot in T.serial(4, annotations={"enable_offset": True}):
    if slot - 2 >= 0:
        for rnd in range(2):                  # topk(g-2)
    if slot < 2:                              # prologue
        ...
    if slot - 1 < 2 and slot - 1 >= 0:
        for kt in range(4):                   # score(g-1)
            ... cl[(slot-1)*4 + ...] ...
```

- 组索引错开：topk 用 `(slot-2)`，score 用 `(slot-1)`；
- 首尾谓词：`2 <= slot`、`slot < 2`、`1 <= slot < 3`；
- 迭代数从 2 变 4（2 个真实迭代 + 2 个 offset 槽）。

### 设备代码

```cpp
for (int32_t w_1 = 0; w_1 < 2; ++w_1) {
  for (int32_t slot = 0; slot < 4; ++slot) {
    if (2 <= slot) { for (rnd < 2) { ...topk... } }
    if (slot < 2) { ...prologue... }
    if ((slot < 3) && (1 <= slot)) { ...q/w copy; for (kt < 4) { gemm/fixpipe/epilogue } }
  }
}
```

### 片上缓冲版本数

`MaterializeMultiBuffer` 的 `tl.manual_multi_buffer` 只有：

```python
{"k_l1.data": 2}
```

- `k_l1`：2 版（`k_l1_version_counter & 1`）；
- `qb/qb_1`、`wb/wb_1`：各 1 版（静态两份，按 slot 复用）；
- `a_ub`、`lg/lg_1`、`ob/ob_1`、`length_pair`、`clv_ub` 等：均 1 版，
  没有版本计数器。

### InsertSync

- 没有拒绝；`C_offset` 正常生成 `kernel.asc`。
- 唯一告警：`Warning: flag MTE3->MTE2: reverse ordering too loose to bound flag reuse.`
- 显式 mode-1 屏障仍在：`InsertSync.tir` 中
  `ascend_cross_core_set_flag(1, "PIPE_MTE3", 0)` /
  `wait_flag(1, "PIPE_MTE2", 0)` 位于 score stage 的 kt 循环之后；
  设备代码里对应 `asc_sync_subblock_arrive/wait`。
- 该屏障在 offset 后的语义：score(g) 的写后屏障在迭代 g+1 末尾，
  topk(g) 在迭代 g+2 开头读取，依赖仍被覆盖。

## 3. 正确性与计时

`validate.py`：CPU Torch 独立参考，校验索引升序/范围/值/第 K 名；
P2/P3 对 `C_offset` 额外做 3 次 NaN 污染 scratch。

| case | B_fix | C_offset | 变化 |
|---|---|---|---|
| P2 p50 | 279.12 µs | 279.77 µs | +0.24% |
| P3 p50 | 552.19 µs | 550.63 µs | −0.28% |
| P2 CANN amort | 218.02 µs | — | C_offset 1.28x |
| P3 CANN amort | 402.06 µs | — | C_offset 1.37x |

- P2/P3 两个变体 correctness 均 pass（含污染重跑）。
- P4–P8（B_fix 公共回退路径）全部 pass：P4 35.0、P5 28.4、P6 22.8、
  P7 22.6、P8 22.8 µs。
- P1：`B_fix` exit 1。

## 4. P1 失败：既有奇数行 bug

P1 = `(B=1, S=512, C=512, ratio=2)` → `n=256`、`topk=256`，不走融合，
回退到 mixed 的 score/topk 两个 kernel。

用 CPU 参考逐行对比 dense score：

```
row 0 (even): dense[0,0] = -inf (vis=0, 正确)
row 1 (odd):  dense[1,0] = 0.0, 期望 38.67
row 2 (even): dense[2,0] = 114.37, 期望 114.37
```

- 所有奇数行错误，偶数行正确；topk 的坏行也全是奇数行（1,3,5,…）。
- **p37 交付 `delivery/indexer_fwd_v41.py` 在 P1 上完全复现**：
  `row1 dense [0.0, -inf, ...]`，期望 38.67。
- 这就是 p38/p39 记录的 `_score_kernel_big` 奇数行 bug 的同类问题
  （P1 走的是 small 路径，说明 small 路径在 `S>1` 时也有同样问题）。
- p38 `e2e.py` 用同一 buggy dense 作参考，所以此前一直通过；
  p40 的 CPU 独立参考第一次把它暴露出来。
- 结论：**不是 p40 回归，是既有正确性 bug**；需要单独修 score kernel。

## 5. 为什么 offset 没有收益

1. AIV 的顺序没有变：offset 后仍是 `topk(g)` 然后 `score(g+1)` 的 epilogue，
   只是把循环下标平移了一位；没有新增同一 AIV 上的并发。
2. 只有 `k_l1` 双缓冲；score 行（`a_ub`）和 epilogue 输出（`lg/ob`）都是
   单版本，无法让 topk(g) 与 score(g+1) 的 UB 操作真正重叠。
3. AIC 与 AIV 的跨组重叠在 B_fix 中已经由两个独立循环天然存在；
   offset 没有改变这一点。
4. 额外 2 次带谓词的 slot 迭代带来少量开销，抵消了可能的微收益。

## 6. 证据与下一步

- 证据：`runs/p40-develop/`（`sources/{B_fix,C_fix,C_offset}.py`、`raw/P1–P8.log`、
  `raw/summary.json`、`lowering.tar.gz` 含三变体的 AutoSchedule/InsertSync/
  MaterializeMultiBuffer/LowerScheduledTIR/kernel.asc）。
- 下一步（按优先级）：
  1. **修 score kernel 奇数行 bug**（P1 已暴露，p37 交付同样受影响）。
  2. 若继续 offset 路线：把 `a_ub`/`lg`/`ob` 也纳入多缓冲，并让 topk 与
     下一组 epilogue 真正交错；否则 offset 只是重排下标。
  3. 复核 `flag MTE3->MTE2` 告警：跨迭代复用同一 flag id 时，建议按 slot 轮转。
