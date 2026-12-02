# p41 result

- Source: todo/p41 build.py from runs/p40-develop/sources/B_fix.py
- TileLang f31c019d; device 3 (main), device 4 (M-split extras)
- Validator blocker: p40/validate.py uses mods["B_fix"]; p41 has no B_fix ->
  KeyError. Shim: mods[names[0]].

## Correctness
- P1 original: fails (odd rows dense=0). q_flat: dense max_abs 4.58e-5, topk pass.
  P1 row1 col0: original 0.0, q_flat 38.6737, expected 38.6737.
- P2/P3 q_flat dense: max_abs 6.10e-5, pass.
- P2/P3 m_split_gm / nosync / ub: pass, incl. 3x NaN-poisoned scratch.
- P4-P8 original/q_flat/scatter_indices: pass.

## Timing (p50 us)
| case | original | q_flat | scatter | m_split_gm | nosync | m_split_ub | CANN |
|---|---|---|---|---|---|---|---|
| P1 | fail | 25.73 | - | - | - | - | 21.48 |
| P2 | - | 279.40 | - | 258.77 | 256.45 | 237.02 | 218.68 |
| P3 | - | 553.93 | - | 518.17 | 514.10 | 457.97 | 400.73 |
| P4 | 41.92 | 41.84 | 42.14 | - | - | - | 13.27 |
| P5 | 44.84 | 43.92 | 44.43 | - | - | - | 15.16 |
| P6 | 30.18 | 30.38 | 29.66 | - | - | - | 20.18 |
| P7 | 22.60 | 22.41 | 22.50 | - | - | - | 22.83 |
| P8 | 22.60 | 22.58 | 22.60 | - | - | - | 20.90 |

- m_split_ub vs q_flat: P2 -15.2%, P3 -17.3%; vs CANN 1.087x / 1.166x.
- short_identity P1: 25.79 us.

## Generated code
- m_split_gm: Fixpipe dual_dst_mode=1 (0b01), dst offsets 0/16384;
  w[base+sid*32]; score write o[base+sid*2048+kt*512] (512 floats);
  topk read o[base+rnd*4096+sid*2048] (2048 floats) -> per-AIV rows.
- m_split_ub: no o gm2ub/ub2gm; epilogue vsts into a_ub[2,2048]; topk reads a_ub.
  a_ub 8->16 KiB; ob0/ob1 unused; peak UB not exposed by artifacts.
