"""Fused score+topk: row-outer, 2 groups (4 rows) per K tile, 2 accumulators.

Score structure = probe_rowouter2 (513 us): each K tile is reused for 2 row
groups (4 rows), 2 L0C accumulators ping-pong, blk_n=512 (1KB lg stride).
Topk then runs on the 4 rows in 2 rounds of 2 rows (M-split dual_copy so each
AIV owns one row; a_ub stays 1 row = 64KB).
"""
import torch
import tilelang
import tilelang.ascend.language as T
from tvm import tirx

H = 32
D = 128
BLK_N = 512
NUM_BLOCKS = 28
VL = 64
QG = 2
NL = 3
CAP = 2048
GPT = 2


def _chunk(n):
    c = min(4096, n)
    while n % c != 0:
        c //= 2
    return c


@tilelang.jit(target="ascend")
def _fused_kernel(m: int, n: int, k: int, h: int = H, d: int = D, blk_n: int = BLK_N,
                  num_blocks: int = NUM_BLOCKS, qg: int = QG, cap: int = CAP, nl: int = NL,
                  gpt: int = GPT):
    half = blk_n // 2
    nchunk = half // VL
    ch = _chunk(n)
    nch = n // ch
    rows_per_tile = qg * gpt
    nrt = m // rows_per_tile
    rq = qg // 2          # rows per AIV per 2-row round

    @T.prim_func
    def main(
        q: T.Tensor((m * h, d), "bfloat16"),
        kk: T.Tensor((n, d), "bfloat16"),
        w: T.Tensor((m, h), "float32"),
        o: T.Tensor((m, n), "float32"),
        out_idx: T.Tensor((m, k), "int32"),
        out_val: T.Tensor((m, k), "float32"),
    ):
        nt = n // blk_n
        with T.Kernel(num_blocks) as bx:
            q_l1a = T.alloc_l1((qg * h, d), "bfloat16")
            q_l1b = T.alloc_l1((qg * h, d), "bfloat16")
            w_a = T.alloc_shared((qg, h), "float32")
            w_b = T.alloc_shared((qg, h), "float32")
            acc0 = T.alloc_l0c((qg * h, blk_n), "float32")
            acc1 = T.alloc_l0c((qg * h, blk_n), "float32")
            lg0 = T.alloc_shared((qg * h, half), "float32")
            lg1 = T.alloc_shared((qg * h, half), "float32")
            ob0 = T.alloc_shared((qg, half), "float32")
            ob1 = T.alloc_shared((qg, half), "float32")
            # topk buffers (per-AIV: rq rows)
            a_ub = T.alloc_shared((rq, n), "float32")
            cum_ub = T.alloc_shared((128,), "uint16")
            m_ub = T.alloc_shared((1,), "float32")
            s_ub = T.alloc_shared((1,), "float32")
            lo_ub = T.alloc_shared((1,), "float32")
            hi_ub = T.alloc_shared((1,), "float32")
            inv_ub = T.alloc_shared((1,), "float32")
            cnt_ub = T.alloc_shared((1,), "int32")
            ngt_ub = T.alloc_shared((1,), "int32")
            run_ub = T.alloc_shared((64,), "int32")
            eqrun_ub = T.alloc_shared((64,), "int32")
            cv_ub = T.alloc_shared((cap,), "float32")
            cif_ub = T.alloc_shared((cap,), "float32")
            ov_ub = T.alloc_shared((rq, k), "float32")
            oif_ub = T.alloc_shared((rq, k), "float32")
            oi_ub = T.alloc_shared((rq, k), "int32")

            for g in T.Persistent([nrt], num_blocks, bx):
                im0 = g * rows_per_tile
                T.copy(q[im0 * h, 0], q_l1a)
                T.copy(q[(im0 + qg) * h, 0], q_l1b)
                T.copy(w[im0, 0], w_a)
                T.copy(w[im0 + qg, 0], w_b)
                for kt in T.Pipelined(nt, num_stages=2):
                    k_l1 = T.alloc_l1((blk_n, d), "bfloat16")
                    T.copy(kk[kt * blk_n, 0], k_l1)
                    for acc, lg, ob, qb, wb, roff in (
                        (acc0, lg0, ob0, q_l1a, w_a, 0),
                        (acc1, lg1, ob1, q_l1b, w_b, qg),
                    ):
                        T.gemm(qb, k_l1, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, lg)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for qi in T.unroll(qg):
                                accv = T.simd.alloc_local((nchunk,), "float32")
                                for c in T.unroll(nchunk):
                                    accv[c] = T.simd.vdup(0.0, "float32", full)
                                for j in T.serial(h):
                                    for c in T.unroll(nchunk):
                                        xr = T.simd.vld(lg[qi * h + j, c * VL])
                                        accv[c] = T.simd.vadd(
                                            accv[c],
                                            T.simd.vmuls(T.simd.vrelu(xr, full), wb[qi, j], full),
                                            full,
                                        )
                                for c in T.unroll(nchunk):
                                    T.simd.vsts(ob[qi, c * VL], accv[c], full)
                        for qi in T.unroll(qg):
                            row = im0 + roff + qi
                            T.dual_copy(ob[qi:qi + 1, 0:half],
                                        o[row:row + 1, kt * blk_n:kt * blk_n + blk_n])
                    if kt == 0:
                        if g >= num_blocks:
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # ---- topk: 4 rows in 2 rounds of 2 (each AIV owns rq=1 row) ----
                            for rnd in T.serial(gpt):
                                rbase = ((g - num_blocks) * rows_per_tile) + rnd * qg
                                T.dual_copy(o[rbase:rbase + qg, 0:n], a_ub)
                                T.ascend_pipe_barrier("PIPE_ALL")
                                for rr in T.serial(rq):
                                    # pass 1: max (accumulator in register across chunks)
                                    with T.SimdVF():
                                        macc = T.simd.alloc_var("float32")
                                        macc = T.simd.vdup(T.float32(-1.0), "float32")
                                        for ci in T.serial(nch):
                                            for c in T.serial(ch // 64):
                                                x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                                macc = T.simd.vmax(macc, T.simd.vcmax(x))
                                        T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                        T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                        m16 = T.simd.pset(16)
                                        z = T.simd.vdup(T.uint16(0), "uint16")
                                        T.simd.vsts(cum_ub[0], z, m16, dist="NORM_B16")
                                    # pass 2: histogram (accumulator in register across chunks)
                                    with T.SimdVF():
                                        m16 = T.simd.pset(16)
                                        m8m4 = T.simd.pset(8, "PAT_M4")
                                        cum = T.simd.alloc_var("uint16")
                                        cum = T.simd.vdup(T.uint16(0), "uint16")
                                        for ci in T.serial(nch):
                                            for c in T.serial(ch // 64):
                                                x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                                y = T.simd.vmins(T.simd.vmuls(x, s_ub[0]), T.float32(127.0))
                                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                                b8 = T.simd.vcvt(s16, "uint8")
                                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                                        T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    cum_ub[127] = T.uint16(65535)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    # level-1 bin search
                                    with T.SimdVF():
                                        m16 = T.simd.pset(16)
                                        cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                        nk = T.uint16(n - k)
                                        mk = T.simd.vcmps(cum, nk, op="le")
                                        onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                        bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                        sv = T.simd.vdupv(T.simd.vld(s_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        lov = T.simd.vdiv(bv, sv)
                                        hiv = T.simd.vdiv(T.simd.vadds(bv, 1.0), sv)
                                        span = T.simd.vsub(hiv, lov)
                                        iv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), span)
                                        T.simd.vsts(lo_ub[0], lov, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(hi_ub[0], hiv, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(inv_ub[0], iv, dist="ONEPT_B32", extent=1)
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    # pass 3: compact candidates >= lo (accumulator in register)
                                    with T.SimdVF():
                                        zr = T.simd.vdup(T.int32(0), "int32")
                                        T.simd.vsts(run_ub[0], zr, dist="NORM_B32")
                                        zf = T.simd.vdup(T.float32(0.0), "float32")
                                        for zc in T.serial(cap // 64):
                                            T.simd.vsts(cv_ub[zc * 64], zf, dist="NORM_B32")
                                    for ci in T.serial(nch):
                                        with T.SimdVF():
                                            runv = T.simd.alloc_var("int32")
                                            runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                                            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                            for c in range(ch // 64):
                                                x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                                mk = T.simd.vcmp(x, lovb, op="ge")
                                                pos = T.simd.vusqz(mk, "int32")
                                                offi = T.simd.vadd(pos, runv)
                                                off = tirx.reinterpret("uint32x64", offi)
                                                T.simd.vscatter(x, cv_ub[0], off, mk)
                                                idx = T.simd.vci(c * 64 + ci * ch, "int32")
                                                idxf = T.simd.vcvt(idx, "float32")
                                                T.simd.vscatter(idxf, cif_ub[0], off, mk)
                                                one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                                totb = T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST")
                                                runv = T.simd.vadd(runv, totb)
                                            T.simd.vsts(run_ub[0], runv, dist="NORM_B32")
                                            T.simd.mem_bar("VST_VLD")
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                    cnt_ub[0] = run_ub[0]
                                    # refinement levels (cum in register)
                                    for lev in T.serial(nl):
                                        cp = ((cnt_ub[0] + 63) >> 6) << 6
                                        with T.SimdVF():
                                            m16 = T.simd.pset(16)
                                            m8m4 = T.simd.pset(8, "PAT_M4")
                                            cum = T.simd.alloc_var("uint16")
                                            cum = T.simd.vdup(T.uint16(0), "uint16")
                                            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                            for c in T.serial(cp >> 6):
                                                x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                                y = T.simd.vmins(T.simd.vmaxs(T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0]), T.float32(0.0)), T.float32(127.0))
                                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                                b8 = T.simd.vcvt(s16, "uint8")
                                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                                            T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                        with T.SimdVF():
                                            m16 = T.simd.pset(16)
                                            cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                            nk = T.uint16(cp - k)
                                            mk = T.simd.vcmps(cum, nk, op="le")
                                            onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                            bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                            lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                            iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")
                                            step = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), iv)
                                            lon = T.simd.vadd(lov, T.simd.vmul(bv, step))
                                            hin = T.simd.vadd(lon, step)
                                            ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), step)
                                            T.simd.vsts(lo_ub[0], lon, dist="ONEPT_B32", extent=1)
                                            T.simd.vsts(hi_ub[0], hin, dist="ONEPT_B32", extent=1)
                                            T.simd.vsts(inv_ub[0], ivn, dist="ONEPT_B32", extent=1)
                                        T.ascend_pipe_barrier("PIPE_ALL")
                                    # output compaction (counters in register)
                                    cp = ((cnt_ub[0] + 63) >> 6) << 6
                                    with T.SimdVF():
                                        ng = T.simd.alloc_var("int32")
                                        ng = T.simd.vdup(T.int32(0), "int32")
                                        lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        for c in T.serial(cp >> 6):
                                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                            gt = T.simd.vcmp(x, lovb, op="gt")
                                            one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                                            ng = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                                        T.simd.vsts(ngt_ub[0], ng, dist="NORM_B32")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        runv = T.simd.alloc_var("int32")
                                        eqrv = T.simd.alloc_var("int32")
                                        runv = T.simd.vdup(T.int32(0), "int32")
                                        eqrv = T.simd.vdup(T.int32(0), "int32")
                                        ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                        needv = T.simd.vsub(T.simd.vdup(T.int32(k), "int32"), ngtv)
                                        lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                        one_i = T.simd.vdup(T.int32(1), "int32")
                                        zero_i = T.simd.vdup(T.int32(0), "int32")
                                        for c in T.serial(cp >> 6):
                                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                            T.simd.vscatter(x, ov_ub[rr, 0], off, keep)
                                            idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                                            T.simd.vscatter(idxf, oif_ub[rr, 0], off, keep)
                                            onek = T.simd.vsel(one_i, zero_i, keep)
                                            runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                            tote = T.simd.vcadd(eqk)
                                            eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                    with T.SimdVF():
                                        for c in T.serial(k // 64):
                                            f = T.simd.vld(oif_ub[rr, c * 64], dist="NORM")
                                            i = T.simd.vcvt(f, "int32")
                                            T.simd.vsts(oi_ub[rr, c * 64], i, dist="NORM_B32")
                                    T.ascend_pipe_barrier("PIPE_ALL")
                                T.dual_copy(ov_ub, out_val[rbase:rbase + qg, 0:k])
                                T.dual_copy(oi_ub, out_idx[rbase:rbase + qg, 0:k])

                if g + num_blocks >= nrt:
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # ---- topk: 4 rows in 2 rounds of 2 (each AIV owns rq=1 row) ----
                    for rnd in T.serial(gpt):
                        rbase = im0 + rnd * qg
                        T.dual_copy(o[rbase:rbase + qg, 0:n], a_ub)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        for rr in T.serial(rq):
                            # pass 1: max (accumulator in register across chunks)
                            with T.SimdVF():
                                macc = T.simd.alloc_var("float32")
                                macc = T.simd.vdup(T.float32(-1.0), "float32")
                                for ci in T.serial(nch):
                                    for c in T.serial(ch // 64):
                                        x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                        macc = T.simd.vmax(macc, T.simd.vcmax(x))
                                T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                                inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                                T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                                m16 = T.simd.pset(16)
                                z = T.simd.vdup(T.uint16(0), "uint16")
                                T.simd.vsts(cum_ub[0], z, m16, dist="NORM_B16")
                            # pass 2: histogram (accumulator in register across chunks)
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                m8m4 = T.simd.pset(8, "PAT_M4")
                                cum = T.simd.alloc_var("uint16")
                                cum = T.simd.vdup(T.uint16(0), "uint16")
                                for ci in T.serial(nch):
                                    for c in T.serial(ch // 64):
                                        x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                        y = T.simd.vmins(T.simd.vmuls(x, s_ub[0]), T.float32(127.0))
                                        s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                        b8 = T.simd.vcvt(s16, "uint8")
                                        T.simd.chistv2(cum, b8, m8m4, bin=0)
                                T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            cum_ub[127] = T.uint16(65535)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # level-1 bin search
                            with T.SimdVF():
                                m16 = T.simd.pset(16)
                                cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                nk = T.uint16(n - k)
                                mk = T.simd.vcmps(cum, nk, op="le")
                                onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                sv = T.simd.vdupv(T.simd.vld(s_ub[0], dist="NORM"), pos="POS_LOWEST")
                                lov = T.simd.vdiv(bv, sv)
                                hiv = T.simd.vdiv(T.simd.vadds(bv, 1.0), sv)
                                span = T.simd.vsub(hiv, lov)
                                iv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), span)
                                T.simd.vsts(lo_ub[0], lov, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(hi_ub[0], hiv, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(inv_ub[0], iv, dist="ONEPT_B32", extent=1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # pass 3: compact candidates >= lo (accumulator in register)
                            with T.SimdVF():
                                zr = T.simd.vdup(T.int32(0), "int32")
                                T.simd.vsts(run_ub[0], zr, dist="NORM_B32")
                                zf = T.simd.vdup(T.float32(0.0), "float32")
                                for zc in T.serial(cap // 64):
                                    T.simd.vsts(cv_ub[zc * 64], zf, dist="NORM_B32")
                            for ci in T.serial(nch):
                                with T.SimdVF():
                                    runv = T.simd.alloc_var("int32")
                                    runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    for c in range(ch // 64):
                                        x = T.simd.vld(a_ub[rr, ci * ch + c * 64], dist="NORM")
                                        mk = T.simd.vcmp(x, lovb, op="ge")
                                        pos = T.simd.vusqz(mk, "int32")
                                        offi = T.simd.vadd(pos, runv)
                                        off = tirx.reinterpret("uint32x64", offi)
                                        T.simd.vscatter(x, cv_ub[0], off, mk)
                                        idx = T.simd.vci(c * 64 + ci * ch, "int32")
                                        idxf = T.simd.vcvt(idx, "float32")
                                        T.simd.vscatter(idxf, cif_ub[0], off, mk)
                                        one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                        totb = T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST")
                                        runv = T.simd.vadd(runv, totb)
                                    T.simd.vsts(run_ub[0], runv, dist="NORM_B32")
                                    T.simd.mem_bar("VST_VLD")
                                T.ascend_pipe_barrier("PIPE_ALL")
                            cnt_ub[0] = run_ub[0]
                            # refinement levels (cum in register)
                            for lev in T.serial(nl):
                                cp = ((cnt_ub[0] + 63) >> 6) << 6
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    m8m4 = T.simd.pset(8, "PAT_M4")
                                    cum = T.simd.alloc_var("uint16")
                                    cum = T.simd.vdup(T.uint16(0), "uint16")
                                    lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    for c in T.serial(cp >> 6):
                                        x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                        y = T.simd.vmins(T.simd.vmaxs(T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0]), T.float32(0.0)), T.float32(127.0))
                                        s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                        b8 = T.simd.vcvt(s16, "uint8")
                                        T.simd.chistv2(cum, b8, m8m4, bin=0)
                                    T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                                T.ascend_pipe_barrier("PIPE_ALL")
                                with T.SimdVF():
                                    m16 = T.simd.pset(16)
                                    cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                    nk = T.uint16(cp - k)
                                    mk = T.simd.vcmps(cum, nk, op="le")
                                    onei = T.simd.vsel(T.simd.vdup(T.int16(1), "int16"), T.simd.vdup(T.int16(0), "int16"), mk)
                                    bv = T.simd.vcvt(T.simd.vdupv(T.simd.vcadd(onei), pos="POS_LOWEST"), "float32")
                                    lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")
                                    step = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), iv)
                                    lon = T.simd.vadd(lov, T.simd.vmul(bv, step))
                                    hin = T.simd.vadd(lon, step)
                                    ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), step)
                                    T.simd.vsts(lo_ub[0], lon, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(hi_ub[0], hin, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(inv_ub[0], ivn, dist="ONEPT_B32", extent=1)
                                T.ascend_pipe_barrier("PIPE_ALL")
                            # output compaction (counters in register)
                            cp = ((cnt_ub[0] + 63) >> 6) << 6
                            with T.SimdVF():
                                ng = T.simd.alloc_var("int32")
                                ng = T.simd.vdup(T.int32(0), "int32")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                    gt = T.simd.vcmp(x, lovb, op="gt")
                                    one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                                    ng = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                                T.simd.vsts(ngt_ub[0], ng, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                runv = T.simd.alloc_var("int32")
                                eqrv = T.simd.alloc_var("int32")
                                runv = T.simd.vdup(T.int32(0), "int32")
                                eqrv = T.simd.vdup(T.int32(0), "int32")
                                ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                                needv = T.simd.vsub(T.simd.vdup(T.int32(k), "int32"), ngtv)
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                one_i = T.simd.vdup(T.int32(1), "int32")
                                zero_i = T.simd.vdup(T.int32(0), "int32")
                                for c in T.serial(cp >> 6):
                                    x = T.simd.vld(cv_ub[c * 64], dist="NORM")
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
                                    T.simd.vscatter(x, ov_ub[rr, 0], off, keep)
                                    idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                                    T.simd.vscatter(idxf, oif_ub[rr, 0], off, keep)
                                    onek = T.simd.vsel(one_i, zero_i, keep)
                                    runv = T.simd.vadd(runv, T.simd.vdupv(T.simd.vcadd(onek), pos="POS_LOWEST"))
                                    tote = T.simd.vcadd(eqk)
                                    eqrv = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.ascend_pipe_barrier("PIPE_ALL")
                            with T.SimdVF():
                                for c in T.serial(k // 64):
                                    f = T.simd.vld(oif_ub[rr, c * 64], dist="NORM")
                                    i = T.simd.vcvt(f, "int32")
                                    T.simd.vsts(oi_ub[rr, c * 64], i, dist="NORM_B32")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.dual_copy(ov_ub, out_val[rbase:rbase + qg, 0:k])
                        T.dual_copy(oi_ub, out_idx[rbase:rbase + qg, 0:k])

    return main


def fused_fwd_topk(q, k, weights, compress_lens, topk):
    m, h, d = q.shape
    n = k.shape[0]
    o = torch.empty((m, n), device=q.device, dtype=torch.float32)
    out_idx = torch.empty((m, topk), device=q.device, dtype=torch.int32)
    out_val = torch.empty((m, topk), device=q.device, dtype=torch.float32)
    _fused_kernel(m, n, topk, h, d, BLK_N, NUM_BLOCKS, QG, CAP, NL, GPT)(
        q.reshape(m * h, d).contiguous(), k.contiguous(), weights.contiguous(),
        o, out_idx, out_val)
    return out_idx, out_val
