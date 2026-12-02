# p39 轮次：融合 score+topk 的 B/C 实验

来源：`todo/p39/README.md`（用户提供）。A = p38 `mixed`（两次 launch 基准），
B = 每核依次处理两组、每组四条 query、融合 GEMM/epilogue/整行 top-k，
C = 与 B 相同但外层两组改 `T.Pipelined(2, num_stages=2)`。
工作机：162，`ASCEND_RT_VISIBLE_DEVICES=3/4`，seed 39。

## 1. 结论先行

1. **B/C 的融合 kernel 正确**（独立 torch 参考，P2/P3 全 0 坏行），
   且比 A 快：P2 −23%、P3 −13%。
2. **原始 B/C 存在 AIV0/AIV1 竞态**：score 行按列分给两个 AIV 写，
   top-k 却按整行读，`PIPE_ALL` 只同步本核，读会看到对端未写完的列。
   预填 NaN 的 scratch 连跑 6 次会出现 0–9 个坏行。
3. **修复**：在 epilogue 写完 `o` 之后、top-k 读 `o` 之前加 AIV 对屏障
   `T.ascend_cross_core_set_flag(1, "PIPE_MTE3", 0)` /
   `T.ascend_cross_core_wait_flag(1, "PIPE_MTE2", 0)`（mode 1 = subblock）。
   修复后 6/6 次 0 坏行；代价 P2 +1.0%、P3 +1.2%。
4. **C 的 `T.Pipelined(2)` 是 no-op**：B/C 的 `device_kernel.asc` 逐字节相同
   （diff 0 行），没有多缓冲、也没有额外重叠。
5. p38 `e2e.py` 把 B/C 判错，是**参考实现 A 的 bug**：A 的 `_score_kernel_big`
   奇数行输出为 0（p37/p38 同样存在），B/C 的可见列分数与 torch 完全一致。
6. 仿真未在本轮完成（全量 P2 单核 30 分钟以上）；已打包手动仿真文件，
   见 §7 与 `/home/w00933195/p39-sim/`。

## 2. 正确性（独立 torch 参考）

校验脚本：`relu(einsum(q,k))·w` 求和 + 逐行 topk，检查索引范围/严格递增/尾部 -1/
值匹配/集合匹配（`atol=rtol=1e-4`）。

| case | A bad_rows | B bad_rows | C bad_rows |
|---|---|---|---|
| P2 (4096×2048) | 2048/4096 | 0/4096 | 0/4096 |
| P3 (8192×2048) | 4096/8192 | 0/8192 | 0/8192 |

- A 的坏行全是**奇数行**：`_score_kernel_big` 的 2 行组第 2 行未写对（p37/p38 同 bug）。
- B/C 的可见列分数与 torch 参考 `maxdiff = 0.0`。
- p38 `e2e.py` 的失败点是 `check_topk` 拿 A 的 dense 作参考，A 奇数行为 0，
  因此把正确的 B/C 判成 `Tensor-likes are not close`；不是 B/C 的 bug。

## 3. 竞态与修复（本轮核心发现）

### 现象

把 `_paired` 的 scratch 先分配成 NaN 再释放（让 `torch.empty` 复用该块），
原始 B 连跑 6 次：坏行 9 / 6 / 0 / 2 / 3 / 2。普通运行多数时候为 0，
因为缓存分配器复用上一次的正确输出，掩盖了未写区域。

### 根因

生成代码里：

- epilogue 写 `o`：`asc_copy_ub2gm_align(o[... + sid*256], ..., 1024 bytes)`，
  `sid` 是 AIV 子核号，每个 AIV 只写每 512 列中的 256 列；
- top-k 读 `o`：`asc_copy_gm2ub_align(o[... + rnd*4096 + sid*2048], ..., 8192 bytes)`，
  每个 AIV 读**整行**（P3 n=2048）。

即 AIV0 读的行包含 AIV1 写的列。两者之间只有
`T.ascend_pipe_barrier("PIPE_ALL")`，而
`asc_sync()` = `pipe_barrier(pipe_t::PIPE_ALL)`（CANN
`impl/c_api/instr_impl/npu_arch_3510/sync_impl/asc_sync_pipe_impl.h:83`），
是**本核**屏障，不是 AIV0/AIV1 之间的同步。

### 修复

在 kt 循环后的 `T.ascend_pipe_barrier("PIPE_ALL")` 之后、`for rnd` 之前：

```python
T.ascend_cross_core_set_flag(1, "PIPE_MTE3", 0)   # mode 1 = subblock
T.ascend_cross_core_wait_flag(1, "PIPE_MTE2", 0)
```

生成到 AIV 分支：

```cpp
asc_sync_subblock_arrive(PIPE_MTE3, 0);
asc_sync_subblock_wait(PIPE_MTE2, 0);
```

AIC 分支不发射（codegen 只把它放进 `if ASC_IS_AIV`）。
修复文件：`runs/p39-develop/sources/B_fix.py`、`C_fix.py`。

### 验证

| 版本 | P2 坏行（poison，5 次） | P3 坏行（poison，6 次） |
|---|---|---|
| B 原始 | 0–?（普通运行偶发） | 9/6/0/2/3/2 |
| B_fix | 0/0/0/0/0 | 0×6 |

## 4. 计时（`probe.measure`，p50，交替顺序，6 采样×10 次）

| case | A | B | C | B_fix |
|---|---|---|---|---|
| P2 | 356.1–356.7 µs | 274.3–275.3 µs | 274.1 µs | 278.0 µs |
| P3 | 625.1–625.6 µs | 544.0–544.7 µs | 544.2 µs | 550.4 µs |

- B/C 相对 A：P2 −23.0%、P3 −13.0%。
- 修复代价：P2 +1.0%、P3 +1.2%。
- C 与 B 的差异在噪声内（≤0.2 µs），与“设备代码相同”一致。

## 5. 生成代码与 CANN 对照

`device_kernel.asc`（P2，533 行）结构：

```cpp
if ASC_IS_AIC {
  for (w_1 < 19) for (slot < 2) {
    copy q -> L1;
    for (kt < 4)
      if (kt*512 < max(cl[im0..im0+3])) {
        copy k -> L1; gemm acc0; gemm acc1;
        asc_copy_l0c2ub(shmem, acc0); asc_copy_l0c2ub(shmem+16384, acc1);
      }
  }
}
if ASC_IS_AIV {
  for (w_2 < 19) for (slot_1 < 2) {
    copy w -> UB;
    for (kt_1 < 4) { epilogue VF; asc_copy_ub2gm_align(o[...]) }
    for (rnd_1 < 2) { copy o -> UB; copy cl_pack -> UB; topk VF; ... }
  }
}
```

- AIC 与 AIV 各自独立循环；AIV 内部 epilogue→写 `o`→读 `o`→topk 串行。
- 跨组重叠只可能发生在 **AIC(g+1 GEMM) 与 AIV(g epilogue+topk)** 之间；
  AIC 不读 `o`，所以不需要等 topk 完成。
- CANN `stem_indexer` 的 `ProcessTopK` 末尾用
  `CrossCoreSetFlag<SI_SYNC_MODE4, PIPE_V>(CROSS_VC_EVENT + loop % MM1_RES_BUFFER_NUM)`
  把 `resMm1Local_` 槽归还 Cube；我们的融合 kernel 没有等价的“topk 完成→归还槽位”
  握手，但也没有 AIC 等 AIV 的依赖，因此不是本轮的性能阻塞点。
  真正缺的是 **AIV0/AIV1 对 scratch `o` 的发布/消费握手**（§3）。

## 6. 端到端（p38 e2e.py，B/C 对 A）

| case | B | C | 说明 |
|---|---|---|---|
| P1 | pass | 507035 | C 在首个 `fp4_fake_quant` 同步遇设备瞬时错误 |
| P2 | exit 1 | exit 1 | 参考 A 的奇数行 bug（§2） |
| P3 | exit 1 | exit 1 | 同上；C 另有一次 507035 |
| P4–P8 | pass | pass | 走 mixed 路径 |

507035 = `device error type 3`，本轮在多张卡上反复出现（含纯 torch 的
`fp4_fake_quant`），判定为设备/驱动瞬时故障，不是 kernel 错误。

## 7. 仿真（未完成，已打包手动执行）

全量 P2 仿真单核 30 分钟以上未出结果；缩小版（64 行/4 block）约 9 分钟、
产物 1.4 GB。已停止所有仿真进程，打包：

- 目录：`/home/w00933195/p39-sim/`
- 压缩包：`/home/w00933195/p39-sim.tar.gz`
  （sha256 `8f24dc6de0597d1b02a405060246ecb22a21f14fc132085bf87bbb9e39054d74`）
- 内容：`sources/{B,C,B_fix,C_fix}.py`、`trace_one.py`、`trace_small.py`、
  `parse_trace.py`、`run_sim.sh`、`README.md`
- 用法：`SMALL=1 DEV=4 ./run_sim.sh` 先跑缩小版；全量用
  `CASE=P2 LAUNCH=2 DEV=4 ./run_sim.sh`；解析用
  `python parse_trace.py <OPPROF_dir> --core core0.veccore0 --csv out.csv`

README 里给出了四个问题的判读方法（组 g topk 与 g+1 GEMM 的区间、
epilogue V 与 topk 的区分、ready/free 与 scratch 依赖、C 的槽位/UB 检查）。

## 8. 下一步

1. 用 `B_fix`/`C_fix` 重跑 p38 `e2e.py` 时，先把参考换成独立 torch 参考
   （或修掉 A 的奇数行 bug），否则会继续误判。
2. 若要继续融合路线：把 AIV 对屏障做成按 slot 的 flag id，避免跨 slot 复用；
   再评估是否值得把 `o` 的 GM 往返改成 UB 内跨 AIV 交换。
3. 交付仍是 p37；`mixed` 的提升与 B/C 融合路径需在修复参考后重新出 P1–P8 口径。
