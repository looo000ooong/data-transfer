# p39 result

- A = p38 mixed, B/C = fused score+topk (todo/p39 build.py)
- Correctness vs independent torch reference:
  - P2: A 2048/4096 bad rows, B 0/4096, C 0/4096
  - P3: A 4096/8192 bad rows, B 0/8192, C 0/8192
  - A bad rows are all odd rows (`_score_kernel_big` bug); p38 e2e used A as reference.
- Timing p50 (us):
  - P2: A 356.1-356.7, B 274.3-275.3, C 274.1, B_fix 278.0
  - P3: A 625.1-625.6, B 544.0-544.7, C 544.2, B_fix 550.4
- Race: AIV0/AIV1 column-split write of `o` vs whole-row read by top-k;
  `asc_sync()` is an intra-core PIPE_ALL barrier. Poisoned scratch shows 0-9 bad rows.
  Fixed with subblock cross-core flags; 6/6 clean; +1.0%/+1.2%.
- C `T.Pipelined(2)` is a no-op: B/C device_kernel.asc byte-identical.
- Simulation not completed; manual package: /home/w00933195/p39-sim.tar.gz
  sha256 8f24dc6de0597d1b02a405060246ecb22a21f14fc132085bf87bbb9e39054d74
