"""Same held-out clips, several checkpoints. usage: embdir folds tag...   ({f} in a tag = fold number; a+b = average the similarities of two models)
One line per dictionary: Top-1/5/10 for the original 1,000-word questions, untrained words, questions about added words, and the guard set (team members at home)."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, paired
D, FO = sys.argv[1:3]; TAGS = sys.argv[3:]
ROWS = [('1000 一支示範', '1000', 'none', '1shot', 0.), ('1000 舊計分', '1000', 'A', 'centre', .04), ('1000 新計分', '1000', 'A', 'mix', .05), ('+語料詞', '+corpus', 'A', 'mix', .05), ('全部', 'all', 'A', 'mix', 0.)]


def one(f):
    F = Fold(D, f); out = {}
    for nm, name, merge, how, bonus in ROWS:
        for t in TAGS:
            ms = [x.format(f=f) for x in t.split('+')]; d = Dict(F, name, ms[0], merge); S = sum(d.sims(F.emb(m), how) for m in ms) / len(ms)
            g = d.guard(F.emb(ms[0]), how, bonus) if len(ms) == 1 and 'g' in F.emb(ms[0]) else {}; out[nm, t] = (d.rank(S, bonus), d.old, d.unt, d.signer, d.ng, g)
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, FO))
    print(f'== folds {FO}  Top-1/5/10')
    for nm, *_ in ROWS:
        ref = None
        for t in TAGS:
            r, old, unt, sg = (np.concatenate([x[nm, t][i] for x in R]) for i in range(4)); ng = int(np.mean([x[nm, t][4] for x in R])); s = f'{nm:10s} {ng:4d}條 {t:14s} | 原 {P(r[old])} | 沒訓練過 {P(r[old & unt])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '')
            for k, n in (('daily', '日常'), ('k42', 'Knee42')):
                g = [x[nm, t][5][k] for x in R if k in x[nm, t][5]]
                if g: s += f' | {n} {P(np.concatenate(g))}'
            if ref is not None: s += ' | 差 ' + ' '.join('%+.1f(%+.1f~%+.1f)' % paired(ref[old], r[old], sg[old], j) for j in (1, 10))
            else: ref = r
            print(s, flush=True)
