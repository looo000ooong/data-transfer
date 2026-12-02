"""Freeze p48 and generate two incremental P2/P3 variants."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected source match count for {old!r}")
    return source.replace(old, new)


def build(out, diagnostic=False):
    control = (ROOT / "runs/p48-develop/sources/p1_live_lengths.py").read_text(encoding="utf-8")
    start = control.index("def _fused_kernel(")
    end = control.index("def indexer_fwd_v41_topk_batched(", start)
    fused = control[start:end]
    for old, new in (
        ('        cl_pack: T.Tensor((m, 64), "int32"),\n', ''),
        ('length_pair = T.alloc_shared((1, 64), "int32")',
         'length_pair = T.alloc_shared((1,), "int32")'),
        ('T.dual_copy(cl_pack[row:row+2, 0:64], length_pair)',
         'T.dual_copy(cl[row:row+qg], length_pair)'),
        ('length_pair[0, 0]', 'length_pair[0]'),
        ('    packed = vis[:, None].expand(m, 64).contiguous()\n', ''),
        ('vis, packed, scratch, ix, val)', 'vis, scratch, ix, val)'),
    ):
        fused = replace_once(fused, old, new)
    live = control[:start] + fused + control[end:]
    guarded = replace_once(
        fused, '                            if clv_ub[0] < n:',
        '                            if clv_ub[0] > k and clv_ub[0] % 64 != 0 and clv_ub[0] < n:',
    )
    variants = {
        "p48_control": control,
        "p49_live_lengths": live,
        "p49_mask_guard": control[:start] + guarded + control[end:],
    }
    if diagnostic:
        decorator = '@tilelang.jit(target="ascend")\ndef _fused_kernel'
        debug = replace_once(live, decorator, '@tilelang.jit(target="ascend", compile_flags=["-g"])\ndef _fused_kernel')
        debug = replace_once(
            debug,
            '    _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)(\n',
            '    kernel = _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)\n'
            '    from os import environ\n'
            '    from pathlib import Path\n'
            '    asc_path = Path(environ["INDEXER_DIAG_ASC"])\n'
            '    if not asc_path.exists():\n'
            '        asc_path.write_text(kernel.get_kernel_source(), encoding="utf-8")\n'
            '    kernel(\n',
        )
        variants["p49_instr"] = debug
    out.mkdir(parents=True)
    for name, source in variants.items():
        compile(source, name, "exec")
        (out / f"{name}.py").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    build(args.out, args.diagnostic)
