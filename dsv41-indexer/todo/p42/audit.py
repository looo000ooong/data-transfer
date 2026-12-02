"""Print scheduling evidence from the p40 lowering archive without extracting it."""
import argparse
from pathlib import Path
import re
import tarfile


def show(archive, variant):
    prefix = f"lower-{variant}"
    with archive.extractfile(f"{prefix}/tl.MaterializeMultiBuffer.tir") as stream:
        ir = stream.read().decode()
    with archive.extractfile(f"{prefix}/kernel.asc") as stream:
        lines = stream.read().decode().splitlines()

    counts = re.findall(r'"tl\.manual_multi_buffer": (\{[^}]*\})', ir)
    print(f"\n{variant} buffer versions: {counts}")
    aic = next(i for i, line in enumerate(lines) if "if ASC_IS_AIC" in line)
    aiv = next(i for i, line in enumerate(lines) if "if ASC_IS_AIV" in line)
    for idx in range(aic, len(lines)):
        line = lines[idx]
        if (idx in (aic, aiv) or re.search(r"for \(int32_t (slot|kt|rnd)", line)
                or "ascend_gemm_l1" in line or "asc_copy_l0c2ub" in line
                or re.search(r"asc_sync_intra_(wait|arrive)\((PIPE_FIX|PIPE_V)", line)
                or (idx < aiv and "asc_sync();" in line)):
            print(f"{idx + 1:4d}  {line.strip()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.archive, "r:gz") as archive:
        for variant in ("B_fix", "C_offset"):
            show(archive, variant)
