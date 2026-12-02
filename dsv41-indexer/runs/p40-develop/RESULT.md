# p40 result

- TileLang f31c019d on 162; B_fix = p39 fused baseline, C_offset = + enable_offset.
- Lowering: C_offset succeeded. AutoSchedule: score(kt) stage 1, topk(rnd) stage 2.
  LowerScheduledTIR: slot loop 0..3, topk(slot-2), score(slot-1), prologue slot<2.
  Device code: for slot<4 { if(2<=slot){rnd}; if(slot<2){prologue}; if(1<=slot<3){kt} }.
  Multi-buffer: only k_l1 (2 versions); a_ub/lg/ob/length_pair single version.
  InsertSync accepted; warning "flag MTE3->MTE2: reverse ordering too loose to bound flag reuse".
- Correctness/timing:
  - P2: B_fix 279.12 us, C_offset 279.77 us (+0.24%), both pass (C_offset 3x NaN poison)
  - P3: B_fix 552.19 us, C_offset 550.63 us (-0.28%), both pass (C_offset 3x NaN poison)
  - P4-P8 (B_fix fallback): pass; 35.0 / 28.4 / 22.8 / 22.6 / 22.8 us
  - CANN amort: P2 218.02 us, P3 402.06 us
- P1 failure is a pre-existing score odd-row bug in the mixed fallback:
  row1 dense[0]=0.0 vs expected 38.67; p37 delivery reproduces. Not a p40 regression.
- Artifacts: sources/, raw/P1-P8.log, raw/summary.json, lowering.tar.gz
