"""TileLang Ascend top-k (per-row, k<=n) producing ascending-index output."""
import torch
import tilelang
import tilelang.ascend.language as T
from tvm import tirx

NL = 3          # refinement levels after the first histogram
CAP = 8192


def _chunk(n):
    c = min(4096, n)
    while n % c != 0:
        c //= 2
    return c


@tilelang.jit(target="ascend")
def _topk_kernel(m: int, n: int, k: int, num_blocks: int = 28, cap: int = CAP, nl: int = NL):
    ch = _chunk(n)
    nch = n // ch
    rows = (m + num_blocks - 1) // num_blocks

    @T.prim_func
    def main(
        logits: T.Tensor((m, n), "float32"),
        out_idx: T.Tensor((m, k), "int32"),
        out_val: T.Tensor((m, k), "float32"),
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
            ngt_ub = T.alloc_shared((1,), "int32")
            need_ub = T.alloc_shared((1,), "int32")
            run_ub = T.alloc_shared((64,), "int32")
            eqrun_ub = T.alloc_shared((64,), "int32")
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
                                y = T.simd.vmins(T.simd.vmuls(x, s_ub[0]), T.float32(127.0))
                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
                                b8 = T.simd.vcvt(s16, "uint8")
                                T.simd.chistv2(cum, b8, m8m4, bin=0)
                            T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")
                        T.ascend_pipe_barrier("PIPE_ALL")
                    # cum[127] == n; for n >= 65536 the uint16 accumulator wraps it to a
                    # small value that would falsely look "<= nk". Pin it above nk.
                    cum_ub[127] = T.uint16(65535)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # ---------------- level-1 bin search ----------------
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
                    # ---------------- pass 3: compact candidates >= lo ----------------
                    with T.SimdVF():
                        zr = T.simd.vdup(T.int32(0), "int32")
                        T.simd.vsts(run_ub[0], zr, dist="NORM_B32")
                        zf = T.simd.vdup(T.float32(0.0), "float32")
                        for zc in T.serial(cap // 64):
                            T.simd.vsts(cv_ub[zc * 64], zf, dist="NORM_B32")
                    for ci in T.serial(nch):
                        T.copy(logits[row, ci * ch:(ci + 1) * ch], a_ub)
                        with T.SimdVF():
                            for c in T.serial(ch // 64):
                                runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                                x = T.simd.vld(a_ub[c * 64], dist="NORM")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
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
                                runn = T.simd.vadd(runv, totb)
                                T.simd.vsts(run_ub[0], runn, dist="NORM_B32")
                                T.simd.mem_bar("VST_VLD")
                        T.ascend_pipe_barrier("PIPE_ALL")
                    cnt_ub[0] = run_ub[0]
                    # ---------------- refinement levels ----------------
                    for lev in T.serial(nl):
                        with T.SimdVF():
                            m16 = T.simd.pset(16)
                            z16 = T.simd.vdup(T.uint16(0), "uint16")
                            T.simd.vsts(cum_ub[0], z16, m16, dist="NORM_B16")
                        cp = ((cnt_ub[0] + 63) >> 6) << 6
                        for c in T.serial(cp >> 6):
                            with T.SimdVF():
                                x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                                lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                                y = T.simd.vmins(T.simd.vmaxs(T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0]), T.float32(0.0)), T.float32(127.0))
                                s16 = T.simd.vcvt(y, "int16", round="ROUND_Z")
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
                    # ---------------- output compaction ----------------
                    cp = ((cnt_ub[0] + 63) >> 6) << 6
                    # pass A: count n_gt = #{x > lo}; keep all of them, then fill
                    # the remaining k-n_gt slots with the smallest values (ties at lo).
                    with T.SimdVF():
                        z = T.simd.vdup(T.int32(0), "int32")
                        T.simd.vsts(ngt_ub[0], z, dist="NORM_B32")
                        T.simd.mem_bar("VST_VLD")
                        for c in T.serial(cp >> 6):
                            ng = T.simd.vld(ngt_ub[0], dist="NORM_B32")
                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                            gt = T.simd.vcmp(x, lovb, op="gt")
                            one = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), gt)
                            ngn = T.simd.vadd(ng, T.simd.vdupv(T.simd.vcadd(one), pos="POS_LOWEST"))
                            T.simd.vsts(ngt_ub[0], ngn, dist="NORM_B32")
                            T.simd.mem_bar("VST_VLD")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # pass B: keep x>lo (all) and the first `need` of x==lo (by index).
                    with T.SimdVF():
                        z = T.simd.vdup(T.int32(0), "int32")
                        T.simd.vsts(run_ub[0], z, dist="NORM_B32")
                        T.simd.vsts(eqrun_ub[0], z, dist="NORM_B32")
                        T.simd.mem_bar("VST_VLD")
                        full = T.simd.pset(32)
                        for c in T.serial(cp >> 6):
                            runv = T.simd.vld(run_ub[0], dist="NORM_B32")
                            eqrv = T.simd.vld(eqrun_ub[0], dist="NORM_B32")
                            ngtv = T.simd.vdupv(T.simd.vld(ngt_ub[0], dist="NORM_B32"), pos="POS_LOWEST")
                            needv = T.simd.vsub(T.simd.vdup(T.int32(k), "int32"), ngtv)
                            x = T.simd.vld(cv_ub[c * 64], dist="NORM")
                            lovb = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")
                            gt = T.simd.vcmp(x, lovb, op="gt")
                            eq = T.simd.vcmp(x, lovb, op="eq")
                            eqp = T.simd.vusqz(eq, "int32")
                            eqtot = T.simd.vadd(eqrv, eqp)
                            ok_eq = T.simd.vcmp(eqtot, needv, op="lt")
                            # vsel on bool operands is unsupported; build int indicators.
                            one_i = T.simd.vdup(T.int32(1), "int32")
                            zero_i = T.simd.vdup(T.int32(0), "int32")
                            gti = T.simd.vsel(one_i, zero_i, gt)
                            oki = T.simd.vsel(one_i, zero_i, ok_eq)
                            # keep = gt OR (eq AND ok): tkeep = eq ? oki : gti
                            tkeep = T.simd.vsel(oki, gti, eq)
                            keep = T.simd.vcmps(tkeep, T.int32(0), op="ne")
                            eqk = T.simd.vsel(oki, zero_i, eq)   # 1 where kept eq
                            pos2 = T.simd.vusqz(keep, "int32")
                            offi2 = T.simd.vadd(pos2, runv)
                            off = tirx.reinterpret("uint32x64", offi2)
                            T.simd.vscatter(x, ov_ub[0], off, keep)
                            idxf = T.simd.vld(cif_ub[c * 64], dist="NORM")
                            T.simd.vscatter(idxf, oif_ub[0], off, keep)
                            onek = T.simd.vsel(T.simd.vdup(T.int32(1), "int32"), T.simd.vdup(T.int32(0), "int32"), keep)
                            tots = T.simd.vcadd(onek)
                            runn = T.simd.vadd(runv, T.simd.vdupv(tots, pos="POS_LOWEST"))
                            T.simd.vsts(run_ub[0], runn, dist="NORM_B32")
                            tote = T.simd.vcadd(eqk)
                            eqrn = T.simd.vadd(eqrv, T.simd.vdupv(tote, pos="POS_LOWEST"))
                            T.simd.vsts(eqrun_ub[0], eqrn, dist="NORM_B32")
                            T.simd.mem_bar("VST_VLD")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    # convert float indices to int32
                    with T.SimdVF():
                        for c in T.serial(k // 64):
                            f = T.simd.vld(oif_ub[c * 64], dist="NORM")
                            i = T.simd.vcvt(f, "int32")
                            T.simd.vsts(oi_ub[c * 64], i, dist="NORM_B32")
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(ov_ub, out_val[row, 0:k])
                    T.copy(oi_ub, out_idx[row, 0:k])
    return main


def topk_tl(logits, k):
    m, n = logits.shape
    kk = min(k, n)
    out_idx = torch.empty((m, kk), device=logits.device, dtype=torch.int32)
    out_val = torch.empty((m, kk), device=logits.device, dtype=torch.float32)
    _topk_kernel(m, n, kk, 56, CAP)(logits.contiguous(), out_idx, out_val)
    return out_idx, out_val
