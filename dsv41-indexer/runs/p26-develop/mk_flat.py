"""Flatten (group, kt) into one T.Pipelined loop; topk fires at the last kt.

Minimal validation: does the z3 modulo scheduler overlap the topk (Vector) with
the next group's cube? If yes, auto-pipelining can be used instead of manual
cross-core flags.
"""
src = open("/tmp/p12/fused_rowouter2.py").read()

old_header = (
    "            for g in T.Persistent([nrt], num_blocks, bx):\n"
    "                im0 = g * rows_per_tile\n"
    "                T.copy(q[im0 * h, 0], q_l1a)\n"
    "                T.copy(q[(im0 + qg) * h, 0], q_l1b)\n"
    "                T.copy(w[im0, 0], w_a)\n"
    "                T.copy(w[im0 + qg, 0], w_b)\n"
    "                for kt in T.Pipelined(nt, num_stages=2):\n"
    "                    k_l1 = T.alloc_l1((blk_n, d), \"bfloat16\")\n"
)
assert src.count(old_header) == 1, src.count(old_header)

new_header = (
    "            nit = (nrt + num_blocks - 1) // num_blocks\n"
    "            for i in T.Pipelined(nit * nt, num_stages=2):\n"
    "                gi = i // nt\n"
    "                kt = i % nt\n"
    "                g = bx + gi * num_blocks\n"
    "                if g < nrt:\n"
    "                    im0 = g * rows_per_tile\n"
    "                    if kt == 0:\n"
    "                        T.copy(q[im0 * h, 0], q_l1a)\n"
    "                        T.copy(q[(im0 + qg) * h, 0], q_l1b)\n"
    "                        T.copy(w[im0, 0], w_a)\n"
    "                        T.copy(w[im0 + qg, 0], w_b)\n"
    "                    k_l1 = T.alloc_l1((blk_n, d), \"bfloat16\")\n"
)
src = src.replace(old_header, new_header)

# --- wrap the topk block (from the barrier after the score body to the end) in
#     ``if kt == nt - 1:`` and indent it by 4 ---
marker = '                T.ascend_pipe_barrier("PIPE_ALL")\n                # ---- topk'
i = src.index(marker)
end_marker = "\n    return main\n"
j = src.index(end_marker)
topk_block = src[i:j]
indented = "\n".join(("        " + ln if ln.strip() else ln) for ln in topk_block.split("\n"))
src = src[:i] + "                    if kt == nt - 1:\n" + indented + src[j:]

open("/tmp/p12/fused_flat.py", "w").write(src)
print("ok", src.count("for i in T.Pipelined"), src.count("if kt == nt - 1"), src.count("if kt == 0"))
