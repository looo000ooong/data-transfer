# 节点结果：lean topk + CV 掩盖穿刺（q 双缓冲 / 形状特化）

<!-- harness-metadata -->
- contract: operator-harness/node-result@4
- project_id: dsv41-indexer
- run_id: p19-develop
- node: develop
- operation: implement
- task: 对话内（用户要求把 V 核完全掩盖在 C 核+fixpipe 下，先穿刺定位阻塞点）
- record_revision: 1
- status: completed
- updated_at: 2026-11-28T19:10:00+08:00
- accuracy_status: pass
- performance_status: measured
- regression_cause: none
- candidate_manifest: none
<!-- /harness-metadata -->

## 1. lean topk（standalone 322 → 120 µs）

在 p18 定位到 compact pass 每块一次 `mem_bar("VST_VLD")` 是元凶后，做了三处「累加器留寄存器」重构：

| 位置 | 改动 | 效果 |
| --- | --- | --- |
| pass 3 compact | 内层展开，running offset 用 `alloc_var` 跨块携带，mem_bar 每 ci 一次 | 322→171 |
| refinement（3 级直方图） | `cum` 寄存器跨块累加，去掉每块 barrier | 171→124 |
| output compaction（两遍） | `ng`/`run`/`eqrun` 寄存器跨块，去掉每块 mem_bar | 124→120 |
| pass1 max / pass2 histogram | `macc`/`cum` 寄存器跨整行 | 120→120（噪声内） |

正确性：1024×16384 / 512×16384 / 16×4096 全部 vdiff 0、gdiff 0、升序 True。
n>32768 保留「按 chunk 读」回退路径（整行 a_ub 256KB 放不下 248KB UB）。

## 2. CV 掩盖穿刺（真实 score kernel 消融，m=1024 n=16384）

| 变体 | µs | 结论 |
| --- | --- | --- |
| full（C9 结构） | 535 | |
| cubeonly | 491 | **fixpipe/vector/写回几乎全被掩盖** |
| nofix | 489 | 去掉 fixpipe 只省 46 |
| novec | 491 | 去掉 epilogue 只省 44 |
| nowrite | 519 | 去掉 UB→GM 只省 16 |
| vec3（vaxpy 3 op） | 535 | FMA 不比 2 op 快 |
| vec2（2 op） | 515 | 少 1 op 只省 20 |

**真正的墙是 cube + K/q 加载，不是 fixpipe/vector。**

### 2.1 q 单缓冲的 WAR 是 cube 空转的主因

| 变体 | µs |
| --- | --- |
| cubeonly（q 单缓冲） | 485 |
| noq（完全不读 q） | 408 |
| q2（显式双缓冲 q_l1a/q_l1b） | **410** |

`q_l1` 在循环外单缓冲 → 每次 `T.copy(q)` 必须等上一次 gemm 读完 → 串行。显式 ping-pong 后 cube 回到 410（≈ 378 TFLOPS 地板 363 的 88%）。

### 2.2 stages=2 只在编译期 shape 下成立

| 配置 | 符号 m,n | 编译期 m,n |
| --- | --- | --- |
| q2 + stages=2 | **703** | **488** |
| q2 + stages=4 | 506 | 502 |

符号 `n` 使 `nt = n // blk_n` 动态 → `T.Persistent([nt*mchunks],...)` trip count 未知，pipeliner 在 stages=2 下无法成立（stages=4 才勉强）。把 `m,n` 作为编译期参数特化后 stages=2 生效。

### 2.3 其它尝试（均更差）

| 变体 | µs |
| --- | --- |
| qg=4 blk=256（M=128） | 631–704 |
| qg=1 blk=512 nacc=4（4 缓冲） | 626–642 |
| qg=2 blk=256 nacc=4 | 733–777 |
| qg=4 blk=512 | L0C 溢出 |

L0C 256KB 只够 2×128KB（qg2/blk512），深 ping-pong 必须缩小 tile，而缩小 tile 的 K/q 重读代价更大。

## 3. 交付结果（交付文件 sha256 c0c3f6a3…）

特化 (m,n) + q 双缓冲 + stages=2 + lean topk。正确性：6/6 set_ok、升序 True、valerr ≤ 6.1e-5。

| case | CANN µs | ours µs | CANN/ours |
| --- | --- | --- | --- |
| dec-512 | 38.8 | 25.2 | 1.54x |
| dec-4k | 46.0 | 25.1 | 1.83x |
| dec-16k | 44.1 | 32.3 | 1.37x |
| dec-32k | 50.0 | 45.1 | 1.11x |
| dec-64k | 62.6 | 51.4 | 1.22x |
| pre-16-2k | 39.9 | 37.7 | 1.06x |
| pre-16-4k | 51.7 | 25.3 | 2.04x |
| pre-128-4k | 54.6 | 48.1 | 1.14x |
| pre-128-8k | 65.8 | 63.0 | 1.04x |
| pre-512-8k | 146.8 | 185.2 | 0.79x |
| pre-512-16k | 266.6 | 322.1 | 0.83x |
| pre-1024-16k | 500.4 | 611.3 | 0.82x |

大 shape 从 C9 的 1.59x 落后收窄到 **1.22x**；decode 与 m≤128 prefill 全部超过 CANN。

## 4. 剩余瓶颈（数据）

- score 497 = cube 410 + ~87µs AIV 未掩盖（vector 340 + UB→GM 122）。
- fixpipe 405 ≈ cube 410 是硬地板（fp32、32 head 归约；bf16/fp16 会破 6e-5）。
- 要把 AIV 完全藏进 cube，需要 CANN 式手动 cross-core flag 双缓冲流水（TileLang 的 `T.Pipelined` 在 2 个 L0C 缓冲下只给 vector 1 个迭代的余量）。
- topk 120 已是整行驻 UB + 寄存器累加的下限；再降需减少全行扫描遍数（max+hist+compact = 3 遍 n）。
