"""Build isolated A/B/C modules from the checked-in p24 and p38 kernels."""
from pathlib import Path
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[2]
MIXED = ROOT / "runs/p38-develop/sources/mixed.py"
FUSED = ROOT / "runs/p24-develop/fused_rowouter2.py"


def section(text, left, right):
    start = text.index(left)
    return text[start:text.index(right, start)]


def build(out):
    mixed = MIXED.read_text(encoding="utf8")
    old = FUSED.read_text(encoding="utf8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "A.py").write_text(mixed, encoding="utf8")
    pre = section(old, '@tilelang.jit', '            q_l1a =')
    pre = pre.replace('        o: T.Tensor', '        cl: T.Tensor((m,), "int32"),\n'
                      '        cl_pack: T.Tensor((m, 64), "int32"),\n        o: T.Tensor')
    pre = pre.replace('kk: T.Tensor((n, d)', 'kk: T.Tensor((m // rows_per_batch * n, d)')
    pre = pre.replace('gpt: int = GPT', 'gpt: int = GPT, rows_per_batch: int = 2048')
    pre = pre.replace('    @T.prim_func', '    scan = True\n    kpad = k\n    @T.prim_func')
    score_alloc = dedent(section(old, '            q_l1a =', '            # topk buffers'))
    top_alloc = dedent(section(mixed, '            a_ub = T.alloc_shared', '            for rr in T.serial(rows)'))
    top_alloc = top_alloc.replace('((max(n, kpad) if n <= 32768 else ch),)', '(1, n)')
    top_alloc += 'length_pair = T.alloc_shared((1, 64), "int32")\n'
    for buf in ('oi_ub', 'ov_ub'):
        top_alloc = top_alloc.replace(f'{buf} = T.alloc_shared((kpad,)', f'{buf} = T.alloc_shared((1, kpad)')
    score = dedent(section(old, '                im0 = g *', '                # ---- topk'))
    score = score.replace('for kt in T.Pipelined(nt,', 'for kt in T.Pipelined(nt,')
    score = score.replace('kk[kt * blk_n', 'kk[(im0 // rows_per_batch) * n + kt * blk_n')
    # Use the same causal pruning in B and C. The last partially visible tile
    # is masked by the consumer. Guard the whole tile, including its K load.
    start = score.index('    k_l1 =')
    end = score.index('\nT.ascend_pipe_barrier', start)
    score = (score[:start] + '    if kt * blk_n < T.max(T.max(cl[im0], cl[im0+1]), '
             'T.max(cl[im0+2], cl[im0+3])):\n' + indent(score[start:end], '    ') + score[end:])
    body = dedent(section(mixed, '                    clv_ub[0] = cl[row]', '\n    return main'))
    body = body.replace('clv_ub[0] = cl[row]', 'T.dual_copy(cl_pack[row:row+2, 0:64], length_pair)\n'
                        'T.ascend_pipe_barrier("PIPE_ALL")\nclv_ub[0] = length_pair[0, 0]')
    body = body.replace('T.copy(logits[row, 0:n], a_ub)', 'T.dual_copy(o[row:row+2, 0:n], a_ub)')
    body = body.replace('logits[row,', 'o[row,')  # streaming branch is statically dead
    body = body.replace('a_ub[', 'a_ub[0, ')
    for buf, dest in [('ov_ub', 'out_val'), ('oi_ub', 'out_idx')]:
        body = body.replace(f'T.copy({buf}[0:k], {dest}[row, 0:k])', 'pass')
        body = body.replace(buf + '[', buf + '[0, ')
    body += '\nT.ascend_pipe_barrier("PIPE_ALL")\nT.dual_copy(ov_ub, out_val[row:row+2, 0:k])\nT.dual_copy(oi_ub, out_idx[row:row+2, 0:k])\n'
    group = score_alloc + top_alloc + score + '\nfor rnd in T.serial(gpt):\n' + indent('row = im0 + rnd*qg\n' + body, '    ')
    wrapper = Path(__file__).with_name('wrapper.inc').read_text(encoding='utf8')
    for name, loop in [('B', 'T.serial(2)'), ('C', 'T.Pipelined(2, num_stages=2)')]:
        kernel = (pre + '            for pair in T.Persistent([nrt // 2], num_blocks, bx):\n'
                  + f'                for slot in {loop}:\n                    g = pair * 2 + slot\n'
                  + indent(group, '                    ') + '\n    return main\n')
        src = mixed + '\nBLK_N = 512\nGPT = 2\n' + kernel + wrapper
        compile(src, name, 'exec')
        (out / f'{name}.py').write_text(src, encoding='utf8')
