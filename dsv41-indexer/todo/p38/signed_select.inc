@tilelang.jit(target="ascend")
def _signed_select(rows: int, width: int, count: int, blocks: int = 56):
    # Exact finite-fp32 reference candidate. One AIV selects a row; binary
    # search on ordered bit patterns avoids subtracting nearly equal scores.
    @T.prim_func
    def main(logits: T.Tensor((rows, width), "float32"),
             lengths: T.Tensor((rows,), "int32"),
             indices: T.Tensor((rows, count), "int32"),
             values: T.Tensor((rows, count), "float32")):
        with T.Kernel(blocks) as bx:
            buf = T.alloc_shared((width,), "float32")
            ix = T.alloc_shared((count,), "int32")
            val = T.alloc_shared((count,), "float32")
            key = T.alloc_shared((1,), "uint32")
            threshold = T.alloc_shared((1,), "float32")
            seen = T.alloc_shared((1,), "int32")
            pos = T.alloc_shared((1,), "int32")
            quota = T.alloc_shared((1,), "int32")
            for rr in T.serial((rows + blocks - 1) // blocks):
                row = rr * blocks + bx
                if row < rows:
                    cl = lengths[row]
                    T.copy(logits[row, 0:width], buf)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    for i in T.serial(count):
                        ix[i] = -1
                        val[i] = -T.infinity("float32")
                    if cl <= count:
                        for i in T.serial(cl):
                            ix[i] = i
                            val[i] = buf[i]
                    else:
                        key[0] = T.uint32(0)
                        for bit in T.serial(32):
                            trial = key[0] | (T.uint32(1) << (31 - bit))
                            # Finite inputs lie between keys 0x00800000 and
                            # 0xff7fffff. Exclude NaN encodings at either end.
                            if trial < T.uint32(0x00800000):
                                key[0] = trial
                            elif trial <= T.uint32(0xff7fffff):
                                raw = T.if_then_else(trial >= T.uint32(0x80000000),
                                                     trial ^ T.uint32(0x80000000), ~trial)
                                threshold[0] = tirx.reinterpret("float32", raw)
                                seen[0] = 0
                                for j in T.serial(cl):
                                    if buf[j] >= threshold[0]:
                                        seen[0] += 1
                                if seen[0] >= count:
                                    key[0] = trial
                        raw = T.if_then_else(key[0] >= T.uint32(0x80000000),
                                             key[0] ^ T.uint32(0x80000000), ~key[0])
                        threshold[0] = tirx.reinterpret("float32", raw)
                        quota[0] = count
                        for j in T.serial(cl):
                            if buf[j] > threshold[0]:
                                quota[0] -= 1
                        pos[0] = 0
                        for j in T.serial(cl):
                            if (buf[j] > threshold[0]) or ((buf[j] == threshold[0]) and (quota[0] > 0)):
                                ix[pos[0]] = j
                                val[pos[0]] = buf[j]
                                pos[0] += 1
                                if buf[j] == threshold[0]:
                                    quota[0] -= 1
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(ix, indices[row, 0:count])
                    T.copy(val, values[row, 0:count])
    return main


def topk_tl(logits, k, cl=None, scan=False):
    rows, width = logits.shape
    if width > 2048:
        return _original_topk(logits, k, cl, scan)
    count = min(k, width)
    if cl is None:
        cl = torch.full((rows,), width, dtype=torch.int32, device=logits.device)
    indices = torch.empty((rows, count), dtype=torch.int32, device=logits.device)
    values = torch.empty_like(indices, dtype=torch.float32)
    _signed_select(rows, width, count)(logits.contiguous(), cl.reshape(-1).to(torch.int32), indices, values)
    return indices, values
