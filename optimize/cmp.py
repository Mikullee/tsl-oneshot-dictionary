"""Same held-out clips, several checkpoints. usage: embdir folds tag...   ({f} in a tag = fold number; a+b = average the similarities of two models)
One line per dictionary, Top-1/5/10: all questions | words without example clips | questions about added words | every word equally likely | guard sets (team members at home) | change from the first tag.
env HOLD=1: development scoring, see evalib.py."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, even, paired, HOLD
ROWS = [('1000 一支示範', '1000', 'none', '1shot', 0.), ('1000 未校正', '1000', 'A', 'mix', .05), ('1000 標準', '1000', 'A', 'std', .06), ('+語料詞 標準', '+corpus', 'A', 'std', .06), ('全部 標準', 'all', 'A', 'std', .03)]   # std = whitened, see evalib.py


def one(a):
    D, f, TAGS = a; F = Fold(D, f); out = {}
    for nm, name, merge, how, bonus in ROWS:
        get = F.white if how == 'std' else F.emb
        for t in TAGS:
            ms = [x.format(f=f) for x in t.split('+')]; d = Dict(F, name, ms[0], merge); assert all(F.emb(m)[k] == F.emb(ms[0])[k] for m in ms for k in ('ck', 'qk', 'ek')); S = sum(d.sims(get(m), how) for m in ms) / len(ms)
            g = [d.guard(get(m), how, bonus) for m in ms[:1] if len(ms) == 1 and 'g' in F.emb(m)]; out[nm, t] = (d.rank(S, bonus), d.old, d.no, d.signer, d.ng, d.pno, g[0] if g else {}, d.qw)
    return out


if __name__ == '__main__':
    D, FO = sys.argv[1:3]; TAGS = sys.argv[3:]
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, [(D, f, TAGS) for f in FO]))
    print(f'== folds {FO}  Top-1/5/10' + ' (開發考法：藏起 20% 的詞)' * HOLD)
    for nm, *_ in ROWS:
        ref = None
        for t in TAGS:
            r, old, no, sg, wd = (np.concatenate([x[nm, t][i] for x in R]) for i in (0, 1, 2, 3, 7)); ng, pno = (np.mean([x[nm, t][i] for x in R]) for i in (4, 5)); s = f'{nm:8s} {ng:4.0f}條 {t:14s} | 考題 {P(r)} | 沒範例 {P(r[no])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '') + (f' | 等機率 {even(r, no, pno)}' if pno > .2 else '')
            for k, n in (('daily', '日常'), ('k42', 'Knee42')):
                g = [x[nm, t][6][k] for x in R if k in x[nm, t][6]]
                if g: s += f' | {n} {P(np.concatenate(g))}'
            if ref is not None: s += ' | 差 ' + ' '.join('%+.1f(%+.1f~%+.1f)' % paired(ref, r, sg, j) for j in (1, 5, 10)) + ' 沒範例(依詞) ' + ' '.join('%+.1f(%+.1f~%+.1f)' % paired(ref[no], r[no], wd[no], j) for j in (1, 5, 10))
            else: ref = r
            print(s, flush=True)
