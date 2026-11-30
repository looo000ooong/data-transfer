lines = open("/tmp/p12/fused_rowouter2.py").read().split("\n")
# 1-indexed: topk block = 117..292 ; kt body ends at 116 ; 293 = "    return main"
head = lines[:116]          # lines 1..116
topk = lines[116:292]       # lines 117..292
tail = lines[292:]          # line 293..


def reindent(block, delta):
    out = []
    for ln in block:
        if ln.strip() == "":
            out.append(ln)
        elif delta >= 0:
            out.append(" " * delta + ln)
        else:
            assert ln.startswith(" " * (-delta)), ln[:20]
            out.append(ln[-delta:])
    return out


# inside kt loop: +8 spaces, im0 -> ((g - num_blocks) * rows_per_tile)
inner = []
for ln in reindent(topk, 12):
    inner.append(ln.replace("im0", "((g - num_blocks) * rows_per_tile)"))

# after Persistent: -4 spaces, keep im0
outer = reindent(topk, 4)

new = []
new += head
new.append("                    if kt == 0:")
new.append("                        if g >= num_blocks:")
new += inner
new.append("                if g + num_blocks >= nrt:")
new += outer
new += tail

open("/tmp/p12/fused_rowouter2_il.py", "w").write("\n".join(new))
print("ok", len(new))
