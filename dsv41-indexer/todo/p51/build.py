"""Generate refinement VF experiments from the verified p50 source."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def fuse_refinement(source, keep_operands):
    # Limit replacement to the two refinement loops, leaving the initial
    # histogram's sentinel and UB handoff in place.
    def update(match):
        loop = match[0]
        removed = (
            'T.simd.vsts(cum_ub[0], cum, m16, dist="NORM_B16")',
            'T.ascend_pipe_barrier("PIPE_ALL")',
            'with T.SimdVF():',
            'm16 = T.simd.pset(16)',
            'cum = T.simd.vld(cum_ub[0], dist="NORM_B16")',
        )
        lines = loop.splitlines(keepends=True)
        pivot = next(i for i, line in enumerate(lines) if line.lstrip().startswith(removed[0]))
        if tuple(line.strip() for line in lines[pivot:pivot+5]) != removed:
            raise ValueError("unexpected refinement histogram handoff")
        del lines[pivot:pivot+5]
        indent = next(line[:len(line)-len(line.lstrip())] for line in lines if "lovb =" in line)
        loop = "".join(lines).replace(indent + "m16 = T.simd.pset(16)\n", "")
        if keep_operands:
            for old, new in (
                ('T.simd.vmuls(T.simd.vsub(x, lovb), inv_ub[0])',
                 'T.simd.vmul(T.simd.vsub(x, lovb), iv)'),
                ('lon = T.simd.vadd(lov,', 'lon = T.simd.vadd(lovb,'),
            ):
                if loop.count(old) != 1:
                    raise ValueError(old)
                loop = loop.replace(old, new)
            inv_line = indent + 'iv = T.simd.vdupv(T.simd.vld(inv_ub[0], dist="NORM"), pos="POS_LOWEST")\n'
            lo_line = indent + 'lov = T.simd.vdupv(T.simd.vld(lo_ub[0], dist="NORM"), pos="POS_LOWEST")\n'
            if loop.count(lo_line + inv_line) != 1:
                raise ValueError("unexpected refinement bound loads")
            loop = loop.replace(lo_line + inv_line, "")
            loop = loop.replace(indent + "for c in T.serial(cp >> 6):\n",
                                inv_line + indent + "for c in T.serial(cp >> 6):\n", 1)
        return loop

    result, count = re.subn(
        r'^[ ]+# -+ refinement levels \(cum in register\) -+\n'
        r'.*?(?=^[ ]+# -+ output compaction)',
        update, source, flags=re.MULTILINE | re.DOTALL,
    )
    if count != 2:
        raise ValueError("expected standalone and fused refinement loops")
    return result


def main(out, diagnostic):
    control = (ROOT / "runs/p50-develop/sources/p50_hist_register.py").read_text(encoding="utf-8")
    variants = {
        "p50_hist_register": control,
        "p51_refine_fused": fuse_refinement(control, keep_operands=False),
        "p51_refine_operands": fuse_refinement(control, keep_operands=True),
    }
    if diagnostic:
        source = variants[diagnostic]
        decorator = '@tilelang.jit(target="ascend")\ndef _fused_kernel'
        launch = '    _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)(\n'
        if source.count(decorator) != 1 or source.count(launch) != 1:
            raise ValueError("unexpected fused kernel entry")
        source = source.replace(
            decorator, '@tilelang.jit(target="ascend", compile_flags=["-g"])\ndef _fused_kernel'
        ).replace(
            launch,
            '    kernel = _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)\n'
            '    from os import environ\n'
            '    from pathlib import Path\n'
            '    asc = Path(environ["INDEXER_DIAG_ASC"])\n'
            '    if not asc.exists():\n'
            '        asc.write_text(kernel.get_kernel_source(), encoding="utf-8")\n'
            '    kernel(\n',
        )
        variants["p51_instr"] = source
    out.mkdir(parents=True)
    for name, code in variants.items():
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--diagnostic", choices=("p50_hist_register", "p51_refine_fused",
                                                "p51_refine_operands"))
    args = parser.parse_args()
    main(args.out, args.diagnostic)
