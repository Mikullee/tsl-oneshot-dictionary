"""Add a second model's similarity with different weights. usage: embdir folds tagA tagB [weights]   ({f} = fold)"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, paired
D, FO, A, B = sys.argv[1:5]; WS = [float(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else [0, .1, .2, .3, .5, .7, 1.]
ROWS = [('1000 一支示範', '1000', 'none', '1shot', 0.), ('1000 新計分', '1000', 'A', 'mix', .05), ('+語料詞', '+corpus', 'A', 'mix', .05)]


def one(f):
    F = Fold(D, f); a, b = A.format(f=f), B.format(f=f); o = {}
    for nm, name, mg, ex, bo in ROWS:
        d = Dict(F, name, a, mg); e = Dict(F, name, b, mg); assert d.qk == e.qk or len(d.qk) >= len(e.qk); i = {k: j for j, k in enumerate(e.qk)}; j = np.array([i.get(k, -1) for k in d.qk])
        assert (d.lab == e.lab).all(); Sa = d.sims(F.emb(a), ex); Sb = e.sims(F.emb(b), ex); Sb = np.where(j[:, None] >= 0, Sb[j], Sb.mean())
        for w in WS: o[nm, w] = (d.rank(Sa + w * Sb, bo), d.old, d.unt, d.signer)
        o[nm, 'B'] = (d.rank(Sb, bo), d.old, d.unt, d.signer)
    return o


if __name__ == '__main__':
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, FO))
    for nm, *_ in ROWS:
        ref = None
        for w in [*WS, 'B']:
            r, old, unt, sg = (np.concatenate([x[nm, w][i] for x in R]) for i in range(4)); ref = r if ref is None else ref
            print(f'{nm:14s} {B if w == "B" else f"{A} + {w:g} x {B}":24s} 原 {P(r[old])} | 沒訓練過 {P(r[old & unt])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '') + ' | 差 ' + ' '.join('%+.1f(%+.1f~%+.1f)' % paired(ref[old], r[old], sg[old], j) for j in (1, 10)))
