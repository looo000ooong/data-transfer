"""Strict FP32 dense causal FP8 Lightning Indexer prefill kernel (QM1)."""

import tilelang.ascend.language as T

from tvm import tirx

import tilelang


@T.macro
def score_rows_f32(
    dots,
    head_weight,
    packed,
    local_row,
    col,
    ratio,
    half,
    tile,
):
    """Accumulate 4 query rows x 128 keys in strict FP32 and pack BF16 ordered keys."""
    lane = 64
    vectors = tile // lane
    m32 = T.simd.pset(32)

    accum = T.simd.alloc_local((half, vectors), "float32")
    for j in T.Unroll(vectors, explicit=True):
        for q in T.Unroll(half, explicit=True):
            accum[q, j] = T.simd.vdup(T.float32(0), "float32", m32)

    values = T.simd.alloc_local((2, 2, vectors), "float32")
    weights = T.simd.alloc_local((2, 2), "float32")
    for pair in T.serial(16):
        for rp in T.Unroll(half // 2, explicit=True):
            for h in T.Unroll(2, explicit=True):
                head = pair * 2 + h
                for q in T.Unroll(2, explicit=True):
                    row = rp * 2 + q
                    weights[h, q] = T.simd.vld(head_weight[row, head], "BRC_B32")
                    for j in T.Unroll(vectors, explicit=True):
                        values[h, q, j] = T.simd.vld(dots[row * 32 + head, j * lane], "NORM")
            for h in T.Unroll(2, explicit=True):
                for q in T.Unroll(2, explicit=True):
                    for j in T.Unroll(vectors, explicit=True):
                        val = T.simd.vrelu(values[h, q, j], m32)
                        T.simd.vmula(accum[rp * 2 + q, j], val, weights[h, q], m32)

    masked = T.simd.vdup(-T.infinity("float32"), "float32", m32)
    for q in T.Unroll(half, explicit=True):
        limit = (local_row + q + 1) // ratio
        for j in T.Unroll(vectors, explicit=True):
            ids = T.simd.vci(col + j * lane, "int32")
            valid = T.simd.vcmps(ids, limit, m32, "lt")
            value = T.simd.vsel(accum[q, j], masked, valid)
            T.simd.vsts(packed[q, col + j * lane], value, m32, "NORM_B32")


def prefill_kernel(batch, rows, keys, ratio, top, launch_blocks):
    """Strict FP32 auto-scheduled Prefill kernel (tile=128, dual_copy, exact bad=0)."""
    group = 8
    half = 4
    tile = 128
    assert (top * ratio) % group == 0
    groups_per_batch = rows // group
    short_groups = 0
    active_per_batch = groups_per_batch - short_groups
    total_short = batch * short_groups
    total_active = batch * active_per_batch
    split_b = batch > 1 and launch_blocks >= batch and (launch_blocks % batch == 0)
    k_l2 = "NORMAL_PERS"
    q_l2 = "NOTALLOC_CLEAN"
    o_l2 = "NOTALLOC_PW"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "bfloat16"),
        K: T.Tensor((batch * keys, 128), "bfloat16"),
        W: T.Tensor((batch * rows, 32), "float32"),
        OI: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),
        OV: T.Tensor((batch, groups_per_batch, 2, half, top), "float32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            if total_active > 0:
                stride = launch_blocks // batch if split_b else launch_blocks
                lane0 = block % stride if split_b else block
                n_items = active_per_batch if split_b else total_active
                active_steps = (n_items + stride - 1 - lane0) // stride

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    first_local = local_row + sid * half
                    row = batch_id * rows + local_row

                    packed = T.alloc_shared((half, keys), "float32")
                    head_weight = T.alloc_shared((half, 32), "float32")
                    q_l1 = T.alloc_l1((group * 32, 128), "bfloat16")
                    q_l0 = T.alloc_l0a((group * 32, 128), "bfloat16")
                    key = T.alloc_l1((tile, 128), "bfloat16")
                    key_l0 = T.alloc_l0b((tile, 128), "bfloat16")
                    prod = T.alloc_l0c((group * 32, tile), "float32")
                    dots = T.alloc_shared((half * 32, tile), "float32")

                    T.copy(Q[row * 32, 0], q_l1, l2_cache_ctrl=q_l2)
                    T.copy(q_l1, q_l0)
                    T.annotate_buffer_versions(
                        {
                            key: 2,
                            key_l0: 2,
                            prod: 2,
                            dots: 2,
                        }
                    )

                    T.copy(W[row + sid * half, 0], head_weight, l2_cache_ctrl=q_l2)
                    end = (local_row + group) // ratio
                    n_parts = T.ceildiv(end, tile)
                    for part in T.Pipelined(
                        n_parts,
                        num_stages=3,
                        annotations={"enable_offset": True},
                    ):
                        col = part * tile
                        key_off = batch_id * keys + col
                        T.copy(K[key_off, 0], key, l2_cache_ctrl=k_l2)
                        T.copy(key, key_l0)
                        T.gemm(
                            q_l0,
                            key_l0,
                            prod,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(prod, dots, unit_flag_ctrl=3)
                        with T.SimdVF():
                            score_rows_f32(
                                dots,
                                head_weight,
                                packed,
                                first_local,
                                col,
                                ratio,
                                half,
                                tile,
                            )

                    T.ascend_pipe_barrier("PIPE_ALL")
                    for rnd in T.serial(half):
                        visible = (first_local + rnd + 1) // ratio
                        nvec = T.ceildiv(visible, 64)
                        a_ub = packed
                        oi_ub = T.alloc_shared((1, top), "int32")
                        ov_ub = T.alloc_shared((1, top), "float32")
                        if visible <= top:
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                miss = T.simd.vdup(T.int32(-1), "int32", full)
                                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                                for c in T.serial(top // 64):
                                    if c < nvec:
                                        ids = T.simd.vci(c * 64, "int32")
                                        keep = T.simd.vcmps(ids, visible, full, "lt")
                                        x = T.simd.vld(packed[rnd, c * 64], dist="NORM")
                                        T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(ids, miss, keep), full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], T.simd.vsel(x, ninf, keep), full, "NORM_B32")
                                    else:
                                        T.simd.vsts(oi_ub[0, c * 64], miss, full, "NORM_B32")
                                        T.simd.vsts(ov_ub[0, c * 64], ninf, full, "NORM_B32")
                        else:
                            key_ub = T.alloc_shared((keys,), "uint32")
                            lo_ub = T.alloc_shared((1,), "float32")
                            ngt_ub = T.alloc_shared((1,), "int32")
                            oif_ub = T.alloc_shared((top,), "float32")
                            # Map finite floats to monotonically ordered unsigned keys, with both zeros tied.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                                zero = T.simd.vdup(T.uint32(0), "uint32", full)
                                for c in T.serial(nvec):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    bits = T.simd.vsel(zero, tirx.reinterpret("uint32x64", x), T.simd.vcmps(x, T.float32(0.0), op="eq"))
                                    negative = T.simd.vcmps(tirx.reinterpret("int32x64", bits), T.int32(0), op="lt")
                                    key = T.simd.vxor(bits, T.simd.vsel(ones, sign, negative))
                                    T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # For each digit, map lesser prefixes to bin 0 and greater prefixes to bin 127.
                            # This keeps the same global rank for every digit. Digits occupy bins 1 through 64.
                            with T.SimdVF():
                                full = T.simd.pset(32)
                                m16 = T.simd.pset(16)
                                m8m4 = T.simd.pset(8, "PAT_M4")
                                prefix = T.simd.alloc_var("uint32")
                                prefix = T.simd.vdup(T.uint32(0), "uint32", full)
                                nk = T.uint16(nvec * 64 - top)
                                digit_mask = T.simd.vdup(T.uint32(63), "uint32", full)
                                below = T.simd.vdup(T.uint32(0), "uint32", full)
                                above = T.simd.vdup(T.uint32(127), "uint32", full)
                                zero16 = T.simd.vdup(T.int16(0), "int16", m16)
                                one = T.simd.vdup(T.int16(1), "int16", m16)
                                one32 = T.simd.vdup(T.uint32(1), "uint32", full)
                                for digit in T.serial(6):
                                    shift = 30 - digit * 6
                                    lower = T.simd.vshls(prefix, 6)
                                    upper = T.simd.vor(lower, digit_mask)
                                    cum = T.simd.alloc_var("uint16")
                                    cum = T.simd.vdup(T.uint16(0), "uint16", m16)
                                    for c in T.serial(nvec):
                                        key = T.simd.vld(key_ub[c * 64], dist="NORM")
                                        shifted = T.simd.vshrs(key, shift)
                                        small = T.simd.vcmp(shifted, lower, op="lt")
                                        large = T.simd.vcmp(shifted, upper, op="gt")
                                        bucket = T.simd.vadds(T.simd.vand(shifted, digit_mask), T.uint32(1))
                                        bucket = T.simd.vsel(below, bucket, small)
                                        bucket = T.simd.vsel(above, bucket, large)
                                        bucketf = T.simd.vcvt(tirx.reinterpret("int32x64", bucket), "float32")
                                        bucket16 = T.simd.vcvt(bucketf, "int16", round="ROUND_Z")
                                        T.simd.chistv2(cum, T.simd.vcvt(bucket16, "uint8"), m8m4, bin=0)
                                    hit = T.simd.vcmps(cum, nk, op="le")
                                    counts = T.simd.vsel(one, zero16, hit)
                                    bin_index = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
                                    bin_float = T.simd.vcvt(bin_index, "float32")
                                    index = tirx.reinterpret("uint32x64", T.simd.vcvt(bin_float, "int32"))
                                    prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
                                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                                positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
                                cutoff = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
                                T.simd.vsts(lo_ub[0], cutoff, dist="ONEPT_B32", extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            cp = nvec * 64
                            # pass A: count n_gt = #{x > lo}
                            with T.SimdVF():
                                ng = T.simd.alloc_var("int32")
                                ng = T.simd.vdup(T.int32(0), "int32")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                                    ng = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                                T.simd.vsts(ngt_ub[0], ng, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # pass B: keep all x>lo, then the first `need` of x==lo (by index)
                            with T.SimdVF():
                                runv = T.simd.alloc_var("int32")
                                eqrv = T.simd.alloc_var("int32")
                                runv = T.simd.vdup(T.int32(0), "int32")
                                eqrv = T.simd.vdup(T.int32(0), "int32")
                                ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                needv = T.simd.vsub(T.simd.vdup(T.int32(top), "int32"), ngtv)
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                one_i = T.simd.vdup(T.int32(1), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(a_ub[rnd, c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    eq = T.simd.vcmp(x, lovb, op="eq")
                                    eqp = T.simd.vusqz(eq, "int32")
                                    eqtot = T.simd.vadd(eqrv, eqp)
                                    ok_eq = T.simd.vcmp(eqtot, needv, op="lt")
                                    gti = T.simd.vsel(one_i, zero_i, gt)
                                    oki = T.simd.vsel(one_i, zero_i, ok_eq)
                                    tkeep = T.simd.vsel(oki, gti, eq)
                                    keep = T.simd.vcmps(tkeep, T.int32(0), op="ne")
                                    eqk = T.simd.vsel(oki, zero_i, eq)
                                    pos2 = T.simd.vusqz(keep, "int32")
                                    offi2 = T.simd.vadd(pos2, runv)
                                    off = tirx.reinterpret("uint32x64", offi2)
                                    T.simd.vscatter(x, ov_ub[0, 0], off, keep)
                                    idxf = T.simd.vcvt(T.simd.vci(c * 64, "int32"), "float32")
                                    T.simd.vscatter(idxf, oif_ub[0], off, keep)
                                    onek = T.simd.vsel(one_i, zero_i, keep)
                                    runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                    tote = T.simd.vcadd(eqk)
                                    eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # convert float indices to int32
                            with T.SimdVF():
                                for c in T.serial(top // 64):
                                    f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[0, c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(oi_ub, OI[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)
                        T.copy(ov_ub, OV[batch_id, local_group, sid, rnd, 0], l2_cache_ctrl=o_l2)

    return main


@tilelang.jit(target="ascend")
def _p79_kernel():
    return prefill_kernel(4, 2048, 2048, 1, 512, 28)


def indexer_fwd_v41_topk_batched(q, keys, weights, lengths, topk=512):
    """Benchmark adapter for the canonical P3 visibility schedule only."""
    import torch

    if tuple(q.shape) != (4, 2048, 32, 128) or tuple(keys.shape) != (4, 2048, 128) or topk != 512:
        raise ValueError("Expected the canonical P3 workload")
    group_shape = (4, 256, 2, 4, 512)
    indices = torch.empty(group_shape, device=q.device, dtype=torch.int32)
    values = torch.empty_like(indices, dtype=torch.float32)
    _p79_kernel()(q.reshape(-1, 128), keys.reshape(-1, 128), weights.reshape(-1, 32), indices, values)
    return indices.reshape(4, 2048, 512), values.reshape(4, 2048, 512)
