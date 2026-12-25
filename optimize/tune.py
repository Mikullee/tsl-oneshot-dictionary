"""Scoring rules on stored vectors, no training. usage: embdir folds tag   ({f} = fold)"""
import sys, collections, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, N
D, FO, TAG = sys.argv[1:4]
NAMES = [('1000', 'A'), ('+corpus', 'A'), ('all', 'A')]


def one(f):
    F = Fold(D, f); z = F.emb(TAG.format(f=f)); out = {}
    for name, mg in NAMES:
        d = Dict(F, name, TAG.format(f=f), mg); base = d.sims(z); q = z['q'][d.qi]; meta = (d.old, d.unt); add = lambda k, S, b=0.: out.__setitem__((name, k), (d.rank(S, b), *meta))
        for b in (0, .01, .02, .03, .04, .06): add(f'bonus {b:.2f}', base, b)
        for w in (1., 3., 5.): add(f'demo weight {w:g} +.02', d.sims(z, True, w), .02)
        # nearest example clip of the same entry
        kn = np.full((len(q), len(d.ws)), -9., np.float32); np.maximum.at(kn.T, d.el, z['e'][d.m] @ q.T); kn = kn[:, d.lab]
        for a in (.2, .4): add(f'centre+nearest {a:g} +.02', np.where(kn > -1, (1 - a) * base + a * kn, base), .02)
        # hub correction: how similar is each entry to clips of OTHER words made by training people
        E = z['e'][d.m]; X = E @ d.rows(z).T; own = d.el[:, None] == d.lab[None]; 
        for k in (10, 50):
            Y = np.where(own, -9, X); h = np.sort(Y, 0)[-k:].mean(0)
            for a in (.3, .6): add(f'hub(train) k{k} a{a:g} +.02', base - a * h, .02)
        for t in (.03, .06):
            Y = np.where(own, -9, X); h = t * np.log(np.exp(Y / t).mean(0)); add(f'qbnorm t{t:g} a.5 +.02', base - .5 * h, .02)
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, FO))
    ks = list(R[0]); last = None
    for k in ks:
        r, old, unt = (np.concatenate([x[k][i] for x in R]) for i in range(3))
        if k[0] != last: print('==', k[0]); last = k[0]
        print(f'{k[1]:26s} 原 {P(r[old])} | 沒訓練過 {P(r[old & unt])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '') + f' | MRR {(1 / r).mean():.4f}')
