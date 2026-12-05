"""P5 exact FP32 top-k fused with the BF16 score on 28 mixed blocks."""

import functools
from pathlib import Path
import sys

import tilelang
import tilelang.ascend.language as T
import torch
from tvm import tirx

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "todo/p82"))
import p82_decode as base

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "p89_p88_kernel",
    Path(__file__).resolve().parents[3] / "runs/p88-develop/sources/p88_hist_quota.py")
_p88 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p88)


indexer_fwd_v41 = base.indexer_fwd_v41
indexer_fwd_v41_batched = base.indexer_fwd_v41_batched
indexer_fwd_v41_topk = base.indexer_fwd_v41_topk
prepare_short_decode = base.prepare_short_decode


@T.macro
def select_f32(packed, visible, oi, ov, row):
    """p80 exact FP32 radix selection, in ascending index order."""
    keys = 2048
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
                    x = T.simd.vld(packed[0, c * 64], dist="NORM")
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
        # For each digit, map lesser prefixes to bin 0 and greater prefixes to bin 127.
        # This keeps the same global rank for every digit. Digits occupy bins 1 through 64.
        with T.SimdVF():
            full = T.simd.pset(32)
            m16 = T.simd.pset(16)
            m8m4 = T.simd.pset(8, "PAT_M4")
            prefix = T.simd.alloc_var("uint32")
            prefix = T.simd.vdup(T.uint32(0), "uint32", full)
            nk = tirx.reinterpret("uint16", T.int16(nvec * 64 - top))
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
                x = T.simd.vld(a_ub[0, c * 64], dist="NORM")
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


def p5_kernel():
    @T.prim_func
    def main(
        q: T.Tensor((16 * 32, 128), "bfloat16"),
        k: T.Tensor((16 * 2048, 128), "bfloat16"),
        weights: T.Tensor((16, 32), "float32"),
        lengths: T.Tensor((16,), "int32"),
        scratch_w: T.Tensor((16, 2048), "float32"),
        scratch_r: T.Tensor((16, 2048), "float32"),
        oi: T.Tensor((16, 512), "int32"),
        ov: T.Tensor((16, 512), "float32"),
    ):
        with T.MixedKernel(28) as (block, sid):
            first = block * 128 // 28
            end = (block + 1) * 128 // 28
            query = T.alloc_l1((32, 128), "bfloat16")
            key = T.alloc_l1((256, 128), "bfloat16")
            query_l0 = T.alloc_l0a((32, 128), "bfloat16")
            key_l0 = T.alloc_l0b((256, 128), "bfloat16")
            products = T.alloc_l0c((32, 256), "float32")
            dots = T.alloc_shared((32, 128), "float32")
            w = T.alloc_shared((32,), "float32")
            tile_scores = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({key: 2, key_l0: 1, products: 2, dots: 2, tile_scores: 2})
            for row in T.serial(first // 8, (end - 1) // 8 + 1):
                T.copy(q[row * 32, 0], query, l2_cache_ctrl="NORMAL_PERS")
                T.copy(query, query_l0)
                T.copy(weights[row, 0:32], w, l2_cache_ctrl="NORMAL_PERS")
                tile_first = T.max(first - row * 8, 0)
                tile_end = T.min(end - row * 8, 8)
                for tile in T.Pipelined(tile_first, tile_end, num_stages=2,
                                        annotations={"enable_offset": True}):
                    col = tile * 256 + sid * 128
                    T.copy(k[row * 2048 + tile * 256, 0], key, l2_cache_ctrl="NORMAL_PERS")
                    T.copy(key, key_l0)
                    T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(products, dots, unit_flag_ctrl=3)
                    with T.SimdVF():
                        score_f32(dots, w, tile_scores)
                    T.copy(tile_scores, scratch_w[row, col:col + 128], l2_cache_ctrl="NORMAL_PERS")

            if sid == 0:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            else:
                T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 8)
                T.ascend_cross_core_wait_flag(0, "PIPE_MTE2", 8)
            for row in T.serial(block * 2 + sid, 16, 56):
                packed = T.alloc_shared((1, 2048), "float32")
                T.copy(scratch_r[row, 0:2048], packed, l2_cache_ctrl="NORMAL_PERS")
                T.ascend_pipe_barrier("PIPE_ALL")
                visible = T.min(2048, T.max(0, lengths[row]))
                select_f32(packed, visible, oi, ov, row)

    return main


@functools.lru_cache(maxsize=16)
def _launch(device):
    return tilelang.compile(p5_kernel(), target="ascend")


def indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk=512, apply_mask=True, offset=0):
    if (topk == 512 and apply_mask and offset == 0
            and tuple(q.shape) == (16, 1, 32, 128) and tuple(k.shape) == (16, 2048, 128)
            and tuple(weights.shape) == (16, 1, 32)
            and base.base._decode_fast_inputs(q, k, weights, lengths) and lengths.numel() == 16):
        scratch = torch.empty((16, 2048), device=q.device, dtype=torch.float32)
        indices = torch.empty((16, 1, 512), device=q.device, dtype=torch.int32)
        values = torch.empty_like(indices, dtype=torch.float32)
        _launch(q.device)(q.view(-1, 128), k.view(-1, 128), weights.view(16, 32), lengths.view(16),
                          scratch, scratch, indices.view(16, 512), values.view(16, 512))
        return indices, values
    if (topk == 512 and apply_mask and offset == 0
            and q.shape == (4, 2048, 32, 128) and k.shape == (4, 2048, 128)
            and weights.shape == (4, 2048, 32)):
        return _p88._paired(q, k, weights, lengths)
    return base.indexer_fwd_v41_topk_batched(q, k, weights, lengths, topk, apply_mask, offset)
