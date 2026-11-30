"""TileLang Ascend top-k (per-row, k<=n) producing ascending-index output."""
import torch
import tilelang
import tilelang.ascend.language as T
from tvm import tirx

NL = 4          # refinement levels after the first histogram
CAP = 8192


def _chunk(n):
    c = min(4096, n)
    while n % c != 0:
        c //= 2
    return c


@tilelang.jit(target="ascend")
def _topk_kernel(m: int, n: int, k: int, num_blocks: int = 28, cap: int = CAP):
    ch = _chunk(n)
    nch = n // ch
    rows = (m + num_blocks - 1) // num_blocks

    @T.prim_func
    def main(
        logits: T.Tensor((m, n), "float32"),
        out_idx: T.Tensor((m, k), "int32"),
        out_val: T.Tensor((m, k), "float32"),
        dbg: T.Tensor((6,), "float32"),
        dbgi: T.Tensor((6,), "int32"),
    ):
        with T.Kernel(num_blocks) as bx:
            a_ub = T.alloc_shared((ch,), "float32")
            cum_ub = T.alloc_shared((128,), "uint16")
            m_ub = T.alloc_shared((1,), "float32")
            s_ub = T.alloc_shared((1,), "float32")
            lo_ub = T.alloc_shared((1,), "float32")
            hi_ub = T.alloc_shared((1,), "float32")
            inv_ub = T.alloc_shared((1,), "float32")
            b_ub = T.alloc_shared((1,), "int16")
            cnt_ub = T.alloc_shared((1,), "int32")
            tot_ub = T.alloc_shared((1,), "int32")
            eqc_ub = T.alloc_shared((1,), "int32")
            tote_ub = T.alloc_shared((1,), "int32")
            cv_ub = T.alloc_shared((cap,), "float32")
            cif_ub = T.alloc_shared((cap,), "float32")
            ov_ub = T.alloc_shared((k,), "float32")
            oif_ub = T.alloc_shared((k,), "float32")
            oi_ub = T.alloc_shared((k,), "int32")

            for rr in T.serial(rows):
                row = bx + rr * num_blocks
                if row < m:
                    # ---------------- pass 1: max ----------------
                    m_ub[0] = T.float32(-1.0)
                    for ci in T.serial(nch):
                        T.copy(logits[row, ci * ch:(ci + 1) * ch], a_ub)
                        with T.SimdVF():
                            macc = T.simd.alloc_var("float32")
                            macc = T.simd.vld(m_ub[0], dist="NORM")
                            for c in T.serial(ch // 64):
                                x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                macc = T.simd.vmax(macc, T.simd.vcmax(x))
                            T.simd.vsts(m_ub[0], macc, dist="ONEPT_B32", extent=1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                    # scale = 127 / max
                    with T.SimdVF():
                        mv = T.simd.vdupv(T.simd.vld(m_ub[0], dist="NORM"), pos="POS_LOWEST")
                        inv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), mv)
                        T.simd.vsts(s_ub[0], inv, dist="ONEPT_B32", extent=1)
                        m16 = T.simd.pset(16)
                        z = T.simd.vdup(T.uint16(0), "uint16")
                        T.simd.vsts(cum_ub[0], z, m16, dist="NORM_B16")
                    # ---------------- pass 2: histogram ----------------
                    for ci in T.serial(nch):
                        T.copy(logits[row, ci * ch:(ci + 1) * ch], a_ub)
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            m8m4 = T.simd.pset(8, "PAT_M4")
                            cum = T.simd.alloc_var("uint16")
                            cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                            for c in T.serial(ch // 64):
                                x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                y = T.simd.vmuls(x, s_ub[0])
                                s16 = T.simd.vcvt(y, "int16", round="ROUND_F")
                                b8 = T.simd.vcvt(s16, "uint8")
                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                            T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                        T.ascend_pipe_barrier("PIPE_ALL")
                    # ---------------- level-1 bin search ----------------
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                        nk = T.uint16(n - k)
                        mk = T.simd.vcmps(cum, nk, op="le")
                        idx = T.simd.vci(0, "int16")
                        zero = T.simd.vdup(T.int16(0), "int16")
                        sel = T.simd.vsel(idx, zero, mk)
                        mx = T.simd.vcmax(sel)
                        T.simd.vsts(b_ub[0], mx, dist="ONEPT_B16", extent=1)
                        sv = T.simd.vdupv(T.simd.vld(s_ub[0], dist="NORM"), pos="POS_LOWEST")
                        bv = T.simd.vcvt(T.simd.vdupv(mx, pos="POS_LOWEST"), "float32")
                        lov = T.simd.vdiv(bv, sv)
                        hiv = T.simd.vdiv(T.simd.vadds(bv, 1.0), sv)
                        span = T.simd.vsub(hiv, lov)
                        iv = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), span)
                        T.simd.vsts(lo_ub[0], lov, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(hi_ub[0], hiv, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(inv_ub[0], iv, dist="ONEPT_B32", extent=1)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    dbg[5] = lo_ub[0]
                    # ---------------- pass 3: compact candidates >= lo ----------------
                    cnt_ub[0] = 0
                    for ci in T.serial(nch):
                        T.copy(logits[row, ci * ch:(ci + 1) * ch], a_ub)
                        with T.SimdVF():
                            for c in T.serial(ch // 64):
                                x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                lovb2 = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                mk = T.simd.vcmp(x, lovb2, op="ge")
                                pos = T.simd.vusqz(mk, "int32")
                                offi = T.simd.vadds(pos, cnt_ub[0])
                                off = tirx.reinterpret("uint32x64", offi)
                                T.simd.vscatter(x, cv_ub[0], off, mk)
                                hi_ub[0] = lo_ub[0]
                                idx = T.simd.vci(c * 64 + ci * ch, "int32")
                                idxf = T.simd.vcvt(idx, "float32")
                                T.simd.vscatter(idxf, cif_ub[0], off, mk)
                                one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), mk)
                                tot = T.simd.vcadd(one)
                                T.simd.vsts(tot_ub[0], tot, dist="ONEPT_B32", extent=1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        cnt_ub[0] = cnt_ub[0] + tot_ub[0]
                    dbgi[5] = tot_ub[0]
                    dbg[4] = hi_ub[0]
                    dbgi[3] = cnt_ub[0]
                    dbgi[5] = tot_ub[0]
                    dbg[4] = hi_ub[0]
                    dbgi[3] = cnt_ub[0]
                    # ---------------- refinement levels ----------------
                    for lev in T.serial(NL):
                        with T.SimdVF():
                            z64 = T.simd.vdup(T.float32(0.0), "float32")
                            T.simd.vsts(cv_ub[((cnt_ub[0] >> 6) << 6)], z64, dist="NORM_B32")
                            m16 = T.simd.pset(16)
                            z16 = T.simd.vdup(T.uint16(0), "uint16")
                            T.simd.vsts(cum_ub[0], z16, m16, dist="NORM_B16")
                        cp = ((cnt_ub[0] + 63) >> 6) << 6
                        for c in T.serial(cp >> 6):
                            with T.SimdVF():
                                x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                y = T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0])
                                s16 = T.simd.vcvt(y, "int16", round="ROUND_F")
                                b8 = T.simd.vcvt(s16, "uint8")
                                m16 = T.simd.pset(16)
                                m8m4 = T.simd.pset(8, "PAT_M4")
                                cum = T.simd.alloc_var("uint16")
                                cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                                T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                            T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            cum = T.simd.vld(cum_ub[0], dist="NORM_B16")
                            nk = T.uint16(cp - k)
                            mk = T.simd.vcmps(cum, nk, op="le")
                            idx = T.simd.vci(0, "int16")
                            zero = T.simd.vdup(T.int16(0), "int16")
                            sel = T.simd.vsel(idx, zero, mk)
                            mx = T.simd.vcmax(sel)
                            T.simd.vsts(b_ub[0], mx, dist="ONEPT_B16", extent=1)
                            lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                            iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")
                            bv = T.simd.vcvt(T.simd.vdupv(mx, pos="POS_LOWEST"), "float32")
                            step = T.simd.vdiv(T.simd.vdup(T.float32(1.0), "float32"), iv)
                            lon = T.simd.vadd(lov, T.simd.vmul(bv, step))
                            hin = T.simd.vadd(lon, step)
                            ivn = T.simd.vdiv(T.simd.vdup(T.float32(127.0), "float32"), step)
                            T.simd.vsts(lo_ub[0], lon, dist="ONEPT_B32", extent=1)
                            T.simd.vsts(hi_ub[0], hin, dist="ONEPT_B32", extent=1)
                            T.simd.vsts(inv_ub[0], ivn, dist="ONEPT_B32", extent=1)
                    dbg[3] = lo_ub[0]
                    dbg[4] = cv_ub[0]
                    # ---------------- output compaction ----------------
                    cp = ((cnt_ub[0] + 63) >> 6) << 6
                    cnt_ub[0] = 0
                    eqc_ub[0] = 0
                    for c in T.serial(cp >> 6):
                        with T.SimdVF():
                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                            gt = T.simd.vcmps(x, lo_ub[0], op="gt")
                            eq = T.simd.vcmps(x, lo_ub[0], op="eq")
                            eqp = T.simd.vusqz(eq, "int32")
                            eqr = T.simd.vadds(eqp, eqc_ub[0])
                            lt = T.simd.vcmps(eqr, T.int32(k - 1), op="le")
                            full = T.simd.pset(32)
                            keep = T.simd.por(gt, T.simd.pand(eq, lt, full), full)
                            pos = T.simd.vusqz(keep, "int32")
                            offi = T.simd.vadds(pos, cnt_ub[0])
                            off = tirx.reinterpret("uint32x64", offi)
                            T.simd.vscatter(x, ov_ub[0], off, keep)
                            idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                            T.simd.vscatter(idxf, oif_ub[0], off, keep)
                            onek = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), keep)
                            tot = T.simd.vcadd(onek)
                            T.simd.vsts(tot_ub[0], tot, dist="ONEPT_B32", extent=1)
                            onee = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), eq)
                            tote = T.simd.vcadd(onee)
                            T.simd.vsts(tote_ub[0], tote, dist="ONEPT_B32", extent=1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        cnt_ub[0] = cnt_ub[0] + tot_ub[0]
                        eqc_ub[0] = eqc_ub[0] + tote_ub[0]
                    # convert float indices to int32
                    with T.SimdVF():
                        for c in T.serial(k // 64):
                            f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                            i = T.simd.vcvt(f, "int32")
                            T.simd.vsts(oi_ub[c * 64], i, dist="NORM_B32")
                    dbg[0] = m_ub[0]
                    dbg[1] = s_ub[0]
                    dbg[2] = lo_ub[0]
                    dbgi[0] = cnt_ub[0]
                    dbgi[1] = eqc_ub[0]
                    dbgi[2] = T.Cast("int32", b_ub[0])
                    T.copy(ov_ub, out_val[row, 0:k])
                    T.copy(oi_ub, out_idx[row, 0:k])
    return main


def topk_tl(logits, k, dbg, dbgi):
    m, n = logits.shape
    kk = min(k, n)
    out_idx = torch.empty((m, kk), device=logits.device, dtype=torch.int32)
    out_val = torch.empty((m, kk), device=logits.device, dtype=torch.float32)
    _topk_kernel(m, n, kk, 28, CAP)(logits.contiguous(), out_idx, out_val, dbg, dbgi)
    return out_idx, out_val
