import tilelang
import tilelang.ascend.language as T
from tvm import tirx


@T.macro
def bucket_radix(keys_ub, vectors, valid_keys, rank, seed, digit_start, result, need):
    # Use the same 64-bin radix rank as p80, split into three-digit stages.
    full = T.simd.pset(32)
    m16 = T.simd.pset(16)
    m8m4 = T.simd.pset(8, "PAT_M4")
    prefix = T.simd.alloc_var("uint32")
    prefix = T.simd.vdup(seed, "uint32", full)
    nk = tirx.reinterpret("uint16", T.int16(rank))
    bits = 7 if digit_start == 0 else 6
    digit_mask = T.simd.vdup(T.uint32((1 << bits) - 1), "uint32", full)
    below = T.simd.vdup(T.uint32(0), "uint32", full)
    above = T.simd.vdup(T.uint32(127), "uint32", full)
    zero16 = T.simd.vdup(T.int16(0), "int16", m16)
    one16 = T.simd.vdup(T.int16(1), "int16", m16)
    one32 = T.simd.vdup(T.uint32(1), "uint32", full)
    for digit in T.serial(2 if digit_start == 0 else 3):
        shift = (25 if digit_start == 0 else 12) - digit * bits
        lower = T.simd.vshls(prefix, bits)
        upper = T.simd.vor(lower, digit_mask)
        cum = T.simd.alloc_var("uint16")
        cum = T.simd.vdup(T.uint16(0), "uint16", m16)
        for c in T.serial(vectors):
            key = T.simd.vld(keys_ub[c * 64], dist="NORM")
            shifted = T.simd.vshrs(key, shift)
            small = T.simd.vcmp(shifted, lower, op="lt")
            large = T.simd.vcmp(shifted, upper, op="gt")
            bucket = T.simd.vand(shifted, digit_mask)
            if digit_start != 0:
                bucket = T.simd.vadds(bucket, T.uint32(1))
            bucket = T.simd.vsel(below, bucket, small)
            bucket = T.simd.vsel(above, bucket, large)
            if digit_start != 0:
                # Rounded-up lanes act as lower keys, paired with the adjusted rank.
                lanes = T.simd.vci(c * 64, "int32")
                bucket = T.simd.vsel(bucket, below, T.simd.vcmps(lanes, valid_keys, full, "lt"))
            bucketf = T.simd.vcvt(tirx.reinterpret("int32x64", bucket), "float32")
            bucket16 = T.simd.vcvt(bucketf, "int16", round="ROUND_Z")
            T.simd.chistv2(cum, T.simd.vcvt(bucket16, "uint8"), m8m4, bin=0)
        hit = T.simd.vcmps(cum, nk, op="le")
        counts = T.simd.vsel(one16, zero16, hit)
        count = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
        index = tirx.reinterpret("uint32x64", T.simd.vcvt(T.simd.vcvt(count, "float32"), "int32"))
        if digit_start == 0:
            prefix = T.simd.vadd(lower, index)
        else:
            prefix = T.simd.vadd(lower, T.simd.vsub(index, one32))
        if digit_start != 0 and digit == 2:
            above = T.simd.vcmps(cum, nk, op="gt")
            big16 = T.simd.vdup(T.int16(32767), "int16", m16)
            selected = T.simd.vsel(tirx.reinterpret("int16x128", cum), big16, above)
            le = T.simd.vdupv(T.simd.vcmin(selected), pos="POS_LOWEST")
            # Inclusive end of the cutoff bin minus the zero-based padded rank.
            le32 = T.simd.vcvt(T.simd.vcvt(le, "float32"), "int32")
            quota = T.simd.vsub(le32, T.simd.vdup(rank, "int32", full))
            T.simd.vsts(need[0], quota, dist="ONEPT_B32", extent=1)
    T.simd.vsts(result[0], prefix, dist="ONEPT_B32", extent=1)


@T.macro
def cutoff_bucket_f32(keys_ub, nvec, rank, capacity, cutoff, need):
    coarse = T.alloc_shared((1,), "uint32")
    compact = T.alloc_shared((capacity,), "uint32")
    compact_size = T.alloc_shared((1,), "int32")
    lower_count = T.alloc_shared((1,), "int32")
    exact = T.alloc_shared((1,), "uint32")
    with T.SimdVF():
        bucket_radix(keys_ub, nvec, nvec * 64, rank, T.uint32(0), 0, coarse, need)
    T.ascend_pipe_barrier("PIPE_ALL")

    with T.SimdVF():
        full = T.simd.pset(32)
        coarse_v = T.simd.vdupv(T.simd.vld(coarse[0]), pos="POS_LOWEST")
        run = T.simd.alloc_var("int32")
        lower = T.simd.alloc_var("int32")
        run = T.simd.vdup(T.int32(0), "int32", full)
        lower = T.simd.vdup(T.int32(0), "int32", full)
        one = T.simd.vdup(T.int32(1), "int32", full)
        zero = T.simd.vdup(T.int32(0), "int32", full)
        for c in T.serial(nvec):
            key = T.simd.vld(keys_ub[c * 64])
            high = T.simd.vshrs(key, 18)
            same = T.simd.vcmp(high, coarse_v, op="eq")
            less = T.simd.vcmp(high, coarse_v, op="lt")
            offset = T.simd.vadd(run, T.simd.vusqz(same, "int32"))
            T.simd.vscatter(key, compact[0], tirx.reinterpret("uint32x64", offset), same)
            run = T.simd.vadd(run, T.simd.vdupv(T.simd.vcadd(T.simd.vsel(one, zero, same)), pos="POS_LOWEST"))
            lower = T.simd.vadd(lower, T.simd.vdupv(T.simd.vcadd(T.simd.vsel(one, zero, less)), pos="POS_LOWEST"))
        T.simd.vsts(compact_size[0], run, dist="ONEPT_B32", extent=1)
        T.simd.vsts(lower_count[0], lower, dist="ONEPT_B32", extent=1)
    T.ascend_pipe_barrier("PIPE_ALL")

    count = compact_size[0]
    blocks = T.ceildiv(count, 64)
    rank_in_bucket = rank - lower_count[0] + blocks * 64 - count
    with T.SimdVF():
        bucket_radix(compact, blocks, count, rank_in_bucket, coarse[0], 3, exact, need)
    T.ascend_pipe_barrier("PIPE_ALL")
    with T.SimdVF():
        full = T.simd.pset(32)
        prefix = T.simd.vld(exact[0])
        sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
        ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
        positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
        score = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
        T.simd.vsts(cutoff[0], score, dist="ONEPT_B32", extent=1)


@T.macro
def select_f32(packed, source_ids, visible, row, merged, oi, ov):
    """p80 exact FP32 radix selection, in ascending index order."""
    keys = 4096
    top = 512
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
                    if merged:
                        ids = T.simd.vld(source_ids[0, c * 64], "NORM_B32")
                    else:
                        ids = T.simd.vci(row * 4096 + c * 64, "int32")
                    x = T.simd.vld(packed[0, c * 64], dist="NORM")
                    T.simd.vsts(oi_ub[0, c * 64], T.simd.vsel(ids, miss, keep), full, "NORM_B32")
                    T.simd.vsts(ov_ub[0, c * 64], T.simd.vsel(x, ninf, keep), full, "NORM_B32")
                else:
                    T.simd.vsts(oi_ub[0, c * 64], miss, full, "NORM_B32")
                    T.simd.vsts(ov_ub[0, c * 64], ninf, full, "NORM_B32")
    else:
        key_ub = T.alloc_shared((keys,), "uint32")
        lo_ub = T.alloc_shared((1,), "float32")
        need_ub = T.alloc_shared((1,), "int32")
        oif_ub = T.alloc_shared((top,), "float32")
        if visible % 64 != 0:
            with T.SimdVF():
                full = T.simd.pset(32)
                first = (nvec - 1) * 64
                ids = T.simd.vci(first, "int32")
                valid = T.simd.vcmps(ids, visible, full, "lt")
                x = T.simd.vld(packed[0, first], dist="NORM")
                ninf = T.simd.vdup(-T.infinity("float32"), "float32", full)
                T.simd.vsts(packed[0, first], T.simd.vsel(x, ninf, valid), full, "NORM_B32")
            T.ascend_pipe_barrier("PIPE_ALL")
        # Map finite floats to monotonically ordered unsigned keys, with both zeros tied.
        with T.SimdVF():
            full = T.simd.pset(32)
            sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
            ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
            zero = T.simd.vdup(T.uint32(0), "uint32", full)
            for c in T.serial(nvec):
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
                bits = T.simd.vsel(zero, tirx.reinterpret("uint32x64", x), T.simd.vcmps(x, T.float32(0.0), op="eq"))
                negative = T.simd.vcmps(tirx.reinterpret("int32x64", bits), T.int32(0), op="lt")
                key = T.simd.vxor(bits, T.simd.vsel(ones, sign, negative))
                T.simd.vsts(key_ub[c * 64], key, full, dist="NORM_B32")
        T.ascend_pipe_barrier("PIPE_ALL")
        if merged:
            cutoff_bucket_f32(key_ub, nvec, nvec * 64 - top, keys, lo_ub, need_ub)
        else:
            # Out-of-prefix keys clamp to the edge bins, preserving the global rank.
            with T.SimdVF():
                full = T.simd.pset(32)
                m16 = T.simd.pset(16)
                m8m4 = T.simd.pset(8, "PAT_M4")
                prefix = T.simd.alloc_var("uint32")
                prefix = T.simd.vdup(T.uint32(0), "uint32", full)
                rank = nvec * 64 - top
                nk = T.Cast("uint16", rank)
                mask_byte = T.simd.vdup(T.uint32(255), "uint32", full)
                low = T.simd.vdup(T.uint32(0), "uint32", full)
                zero16 = T.simd.vdup(T.int16(0), "int16", m16)
                one16 = T.simd.vdup(T.int16(1), "int16", m16)
                big16 = T.simd.vdup(T.int16(32767), "int16", m16)
                for digit in T.serial(4):
                    shift = 24 - digit * 8
                    lower = T.simd.vshls(prefix, 8)
                    upper = T.simd.vor(lower, mask_byte)
                    first = T.simd.alloc_var("uint16")
                    second = T.simd.alloc_var("uint16")
                    first = T.simd.vdup(T.uint16(0), "uint16", m16)
                    second = T.simd.vdup(T.uint16(0), "uint16", m16)
                    for c in T.serial(nvec):
                        key = T.simd.vld(key_ub[c * 64], dist="NORM")
                        shifted = T.simd.vshrs(key, shift)
                        small = T.simd.vcmp(shifted, lower, op="lt")
                        large = T.simd.vcmp(shifted, upper, op="gt")
                        byte = T.simd.vand(shifted, mask_byte)
                        byte = T.simd.vsel(low, byte, small)
                        byte = T.simd.vsel(mask_byte, byte, large)
                        bytef = T.simd.vcvt(tirx.reinterpret("int32x64", byte), "float32")
                        byte16 = T.simd.vcvt(bytef, "int16", round="ROUND_Z")
                        bins = T.simd.vcvt(byte16, "uint8")
                        T.simd.chistv2(first, bins, m8m4, bin=0)
                        T.simd.chistv2(second, bins, m8m4, bin=1)
                    hit0 = T.simd.vcmps(first, nk, op="le")
                    hit1 = T.simd.vcmps(second, nk, op="le")
                    counts = T.simd.vadd(T.simd.vsel(one16, zero16, hit0), T.simd.vsel(one16, zero16, hit1))
                    bin_index = T.simd.vdupv(T.simd.vcadd(counts), pos="POS_LOWEST")
                    index = tirx.reinterpret("uint32x64", T.simd.vcvt(T.simd.vcvt(bin_index, "float32"), "int32"))
                    prefix = T.simd.vadd(lower, index)
                    if digit == 3:
                        first_gt = T.simd.vsel(big16, tirx.reinterpret("int16x128", first), hit0)
                        second_gt = T.simd.vsel(big16, tirx.reinterpret("int16x128", second), hit1)
                        le = T.simd.vdupv(T.simd.vcmin(T.simd.vmin(first_gt, second_gt)), pos="POS_LOWEST")
                        le32 = T.simd.vcvt(T.simd.vcvt(le, "float32"), "int32")
                        quota = T.simd.vsub(le32, T.simd.vdup(rank, "int32", full))
                        T.simd.vsts(need_ub[0], quota, dist="ONEPT_B32", extent=1)
                sign = T.simd.vdup(T.uint32(2147483648), "uint32", full)
                ones = T.simd.vdup(T.uint32(4294967295), "uint32", full)
                positive = T.simd.vcmps(tirx.reinterpret("int32x64", prefix), T.int32(0), op="lt")
                cutoff = tirx.reinterpret("float32x64", T.simd.vxor(prefix, T.simd.vsel(sign, ones, positive)))
                T.simd.vsts(lo_ub[0], cutoff, dist="ONEPT_B32", extent=1)
        T.ascend_pipe_barrier("PIPE_ALL")
        cp = nvec * 64
        # pass B: keep all x>lo, then the first `need` of x==lo (by index)
        with T.SimdVF():
            runv = T.simd.alloc_var("int32")
            eqrv = T.simd.alloc_var("int32")
            runv = T.simd.vdup(T.int32(0), "int32")
            eqrv = T.simd.vdup(T.int32(0), "int32")
            needv = T.simd.vdupv(T.simd.vld(need_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
            one_i = T.simd.vdup(T.int32(1), "int32")
            zero_i = T.simd.vdup(T.int32(0), "int32")
            for c in T.serial(cp >> 6):
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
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
                if merged:
                    selected_ids = T.simd.vld(source_ids[0, c * 64], "NORM_B32")
                else:
                    selected_ids = T.simd.vci(row * 4096 + c * 64, "int32")
                idxf = T.simd.vcvt(selected_ids, "float32")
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
    T.copy(oi_ub[0, 0:512], oi[row, 0:512])
    T.copy(ov_ub[0, 0:512], ov[row, 0:512])


@T.macro
def score_f32(dots, w, tile_scores):
    full = T.simd.pset(32)
    score = T.simd.alloc_local((2,), "float32")
    for c in T.unroll(2):
        score[c] = T.simd.vdup(T.float32(0), "float32", full)
    for head in T.serial(32):
        for c in T.unroll(2):
            x = T.simd.vld(dots[head, c * 64], "NORM")
            score[c] = T.simd.vadd(score[c], T.simd.vmuls(T.simd.vrelu(x, full), w[head], full), full)
    for c in T.unroll(2):
        T.simd.vsts(tile_scores[c * 64], score[c], full, "NORM_B32")


@T.macro
def handoff(flag):
    # Issue arrival before wait on both subblocks, even when scheduled on different pipes.
    for phase in T.serial(2):
        if phase == 0:
            T.ascend_cross_core_set_flag(0, "PIPE_MTE3", flag)
        else:
            T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", flag)


def long_kernel():
    @T.prim_func
    def main(
        q: T.Tensor((32, 128), "bfloat16"),
        k: T.Tensor((32768, 128), "bfloat16"),
        weights: T.Tensor((32,), "float32"),
        lengths: T.Tensor((1,), "int32"),
        scores_w: T.Tensor((32768,), "float32"),
        scores_r: T.Tensor((32768,), "float32"),
        cand_iw: T.Tensor((8, 512), "int32"),
        cand_vw: T.Tensor((8, 512), "float32"),
        cand_ir: T.Tensor((1, 4096), "int32"),
        cand_vr: T.Tensor((1, 4096), "float32"),
        oi: T.Tensor((1, 512), "int32"),
        ov: T.Tensor((1, 512), "float32"),
    ):
        with T.MixedKernel(28) as (block, sid):
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2})
            T.copy(q, query, l2_cache_ctrl="NORMAL_PERS")
            T.copy(query, query_l0)
            T.copy(weights, w, l2_cache_ctrl="NORMAL_PERS")
            first = block * 128 // 28
            end = (block + 1) * 128 // 28
            for tile in T.Pipelined(first, end, num_stages=2, annotations={"enable_offset": True}):
                col = tile * 256 + sid * 128
                T.copy(k[tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                T.copy(key, key_l0)
                T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                T.dual_copy(products, dots, unit_flag_ctrl=3)
                with T.SimdVF():
                    score_f32(dots, w, tile_scores)
                T.copy(tile_scores, scores_w[col:col + 128], l2_cache_ctrl="NORMAL_PERS")
            handoff(8)

            for shard in T.serial(block * 2 + sid, 8, 56):
                packed = T.alloc_shared((1, 4096), "float32")
                T.copy(scores_r[shard * 4096:shard * 4096 + 4096], packed, l2_cache_ctrl="NORMAL_PERS")
                T.ascend_pipe_barrier("PIPE_ALL")
                visible = T.min(4096, T.max(0, lengths[0] - shard * 4096))
                select_f32(packed, packed, visible, shard, False, cand_iw, cand_vw)
            handoff(9)

            for row in T.serial(block * 2 + sid, 1, 56):
                candidate_ids = T.alloc_shared((1, 4096), "int32")
                candidate_vals = T.alloc_shared((1, 4096), "float32")
                T.copy(cand_ir, candidate_ids, l2_cache_ctrl="NORMAL_PERS")
                T.copy(cand_vr, candidate_vals, l2_cache_ctrl="NORMAL_PERS")
                T.ascend_pipe_barrier("PIPE_ALL")
                visible = T.min(32768, T.max(0, lengths[0]))
                count = T.if_then_else(visible <= 512, visible, 4096)
                select_f32(candidate_vals, candidate_ids, count, row, True, oi, ov)

    return main


def selector_kernel():
    @T.prim_func
    def main(
        scores: T.Tensor((1, 4096), "float32"),
        lengths: T.Tensor((1,), "int32"),
        oi: T.Tensor((1, 512), "int32"),
        ov: T.Tensor((1, 512), "float32"),
    ):
        with T.Kernel(1) as block:
            packed = T.alloc_shared((1, 4096), "float32")
            T.copy(scores, packed)
            T.ascend_pipe_barrier("PIPE_ALL")
            select_f32(packed, packed, lengths[0], block, False, oi, ov)

    return main
