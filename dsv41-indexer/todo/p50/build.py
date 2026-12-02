"""Generate independent selector experiments from the verified p49 control."""
import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected source match count for {old!r}")
    return source.replace(old, new)


def histogram_register(source, selector):
    start = source.index(f"def {selector}(")
    end = source.index("\n    return main", start)
    kernel = source[start:end]
    section = re.search(
        r'^(?P<indent> +)# scale = 127 / max\n(?P<scale>.*?)'
        r'^(?P=indent)# -+ pass 2: histogram -+\n'
        r'(?P=indent)if n <= 32768:\n(?P<short>.*?)^(?P=indent)else:\n',
        kernel, re.DOTALL | re.MULTILINE,
    )
    if section is None:
        raise ValueError(f"first histogram not found in {selector}")
    indent = section["indent"]
    scale = ["    " + line for line in section["scale"].splitlines(keepends=True)]
    if len(scale) != 7 or "T.simd.vsts(s_ub[0]" not in scale[3]:
        raise ValueError(f"unexpected scale and histogram initialization in {selector}")
    # Keep the same scale store for bin search. The in-UB scan can use the
    # replicated register directly and initializes its own histogram register.
    short = replace_once(section["short"], indent + "    with T.SimdVF():\n", "".join(scale[:4]))
    short = replace_once(short, "T.simd.vmuls(x, s_ub[0])", "T.simd.vmul(x, inv)")
    streaming_scale = "".join(scale)
    replacement = (
        indent + "if n <= 32768:\n" + short
        + indent + "else:\n" + streaming_scale
    )
    kernel = kernel[:section.start()] + replacement + kernel[section.end():]
    return source[:start] + kernel + source[end:]


def build(out):
    source = (ROOT / "runs/p49-develop/sources/p48_control.py").read_text(encoding="utf-8")
    start = source.index("def _fused_kernel(")
    end = source.index("\n    return main", start)
    guarded = replace_once(
        source[start:end],
        "                            if clv_ub[0] < n:",
        "                            if clv_ub[0] > k and clv_ub[0] % 64 != 0 and clv_ub[0] < n:",
    )
    hist = histogram_register(histogram_register(source, "_topk_kernel"), "_fused_kernel")
    debug = replace_once(
        source,
        '@tilelang.jit(target="ascend")\ndef _fused_kernel',
        '@tilelang.jit(target="ascend", compile_flags=["-g"])\ndef _fused_kernel',
    )
    debug = replace_once(
        debug,
        "    _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)(\n",
        '    kernel = _fused_kernel(m, n, 512, cap=2048, rows_per_batch=rows)\n'
        '    from os import environ\n'
        '    from pathlib import Path\n'
        '    asc = Path(environ["INDEXER_DIAG_ASC"])\n'
        '    if not asc.exists():\n'
        '        asc.write_text(kernel.get_kernel_source(), encoding="utf-8")\n'
        '    kernel(\n',
    )
    variants = {
        "p48_control": source,
        "p50_packed_guard": source[:start] + guarded + source[end:],
        "p50_hist_register": hist,
        "p50_packed_instr": debug,
    }
    out.mkdir(parents=True)
    for name, code in variants.items():
        compile(code, name, "exec")
        (out / f"{name}.py").write_text(code, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
